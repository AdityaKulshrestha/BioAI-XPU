"""Fused replacement for e3nn's per-path tensor product (shared_weights=False, all 'uvw' paths, 1 copy of each sh irrep).

e3nn emits one small einsum/bmm per path (dozens per layer). Here every output irrep is a single
batched matmul over the concatenation of all paths feeding it:

    out_o[e, w, m3] = sum_{(path k, u)} W_o[e, (k,u), w] * y[e, (k,u), m3]
    y[e, (k,u), m3] = sum_{m1} x_k[e, u, m1] * A_k[e, m1, m3],   A_k[e, m1, m3] = sum_{m2} C_k[m1,m2,m3] sh[e,m2]

C_k (path coefficients incl. e3nn normalisation) is extracted numerically from the original TensorProduct,
so any irreps_in / irreps_out / irreps_in2 (multiplicity 1 each) are supported. The TP weights are
consumed in a regrouped layout; `weight_perm` reorders the last Linear of the weight-generating MLP once
so no per-edge copy is needed.
"""
import copy
import os
import sys

import torch
import torch.nn as nn
from e3nn import o3


_SYCL = None


def _sycl_ext():
    """Load the prebuilt SYCL extension (models/sycl_tp/build.sh); None if missing."""
    global _SYCL
    if _SYCL is None:
        here = os.environ.get('DD_SYCL_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sycl_tp')
        sys.path.insert(0, here)
        try:
            import fused_tp_sycl
            _SYCL = fused_tp_sycl
        except ImportError:
            _SYCL = False
    return _SYCL


def supports(tp):
    return (isinstance(tp, o3.TensorProduct) and not tp.shared_weights and not tp.internal_weights
            and all(m == 1 for m, _ in tp.irreps_in2)
            and all(ins.connection_mode == 'uvw' and ins.has_weight for ins in tp.instructions))


class FusedTP(nn.Module):
    def __init__(self, tp):
        super().__init__()
        assert supports(tp)
        self.irreps_in1, self.irreps_in2, self.irreps_out = tp.irreps_in1, tp.irreps_in2, tp.irreps_out
        self.weight_numel = tp.weight_numel
        self.in_dim, self.sh_dim = self.irreps_in1.dim, self.irreps_in2.dim
        in_sl, sh_sl, out_sl = self.irreps_in1.slices(), self.irreps_in2.slices(), self.irreps_out.slices()
        m1max = max(2 * ir.l + 1 for _, ir in self.irreps_in1)

        # offsets of each instruction's weight block in the original flat weight vector
        w_off, off = [], 0
        for ins in tp.instructions:
            w_off.append(off)
            off += ins.path_shape[0] * ins.path_shape[1] * ins.path_shape[2]

        # numeric extraction of C_k[m1, m2, m3] (one-hot probe through the original TP)
        probe = copy.deepcopy(tp).cpu().double()
        coeffs = []
        for k, ins in enumerate(tp.instructions):
            ir1, ir2, ir3 = (self.irreps_in1[ins.i_in1].ir, self.irreps_in2[ins.i_in2].ir, self.irreps_out[ins.i_out].ir)
            d1, d2, d3 = ir1.dim, ir2.dim, ir3.dim
            B = d1 * d2
            x = torch.zeros(B, self.in_dim, dtype=torch.float64)
            s = torch.zeros(B, self.sh_dim, dtype=torch.float64)
            w = torch.zeros(B, self.weight_numel, dtype=torch.float64)
            for m1 in range(d1):
                for m2 in range(d2):
                    b = m1 * d2 + m2
                    x[b, in_sl[ins.i_in1].start + m1] = 1.0  # u = 0
                    s[b, sh_sl[ins.i_in2].start + m2] = 1.0
            w[:, w_off[k]] = 1.0  # (u=0, v=0, w=0)
            with torch.no_grad():
                y = probe(x, s, w)
            o0 = out_sl[ins.i_out].start
            coeffs.append(y[:, o0:o0 + d3].reshape(d1, d2, d3).float())

        x_idx, k_idx, g_meta, perm = [], [], [], []
        kbase = 0
        for io, (wmul, ir3) in enumerate(self.irreps_out):
            d3 = ir3.dim
            paths = [k for k, ins in enumerate(tp.instructions) if ins.i_out == io]
            if not paths:
                g_meta.append(None)
                continue
            cg = []
            for j, k in enumerate(paths):
                ins = tp.instructions[k]
                u, _, w_ = ins.path_shape
                d1 = self.irreps_in1[ins.i_in1].ir.dim
                d2 = self.irreps_in2[ins.i_in2].ir.dim
                c = torch.zeros(self.sh_dim, m1max, d3)
                s0 = sh_sl[ins.i_in2].start
                c[s0:s0 + d2, :d1, :] = coeffs[k].permute(1, 0, 2)
                cg.append(c.reshape(self.sh_dim, m1max * d3))
                base = in_sl[ins.i_in1].start
                for uu in range(u):
                    x_idx.append([base + uu * d1 + m if m < d1 else self.in_dim for m in range(m1max)])
                    k_idx.append(j)
                perm.append(torch.arange(w_off[k], w_off[k] + u * w_))
            K = sum(tp.instructions[k].path_shape[0] for k in paths)
            # block-diagonal gather index: row r of path j reads its m1 values into block j, zero column elsewhere
            bidx = torch.full((K, len(paths) * m1max), self.in_dim, dtype=torch.long)
            for r in range(K):
                j = k_idx[kbase + r]
                bidx[r, j * m1max:(j + 1) * m1max] = torch.tensor(x_idx[kbase + r])
            self.register_buffer(f'bidx{io}', bidx.reshape(-1))
            self.register_buffer(f'cg{io}', torch.cat(cg, 1))  # [sh_dim, P*m1max*d3]
            g_meta.append((len(paths), kbase, K, wmul, d3))
            kbase += K
        self.g_meta, self.m1max = g_meta, m1max
        self.use_sycl = os.environ.get('DD_SYCL', '0') == '1'
        if self.use_sycl:
            assert _sycl_ext(), 'DD_SYCL=1 but the SYCL extension is not built (run models/sycl_tp/build.sh)'
            self.out_off = [sl.start for sl in out_sl]
            self.register_buffer('xidx32', torch.tensor(x_idx, dtype=torch.int32))
            self.register_buffer('kj32', torch.tensor(k_idx, dtype=torch.int32))
        self.register_buffer('x_idx', torch.tensor(x_idx, dtype=torch.long))
        self.register_buffer('k_idx', torch.tensor(k_idx, dtype=torch.long))
        self.register_buffer('weight_perm', torch.cat(perm))

    def _forward_sycl(self, x, sh, weight):
        with torch.autocast(device_type=x.device.type, enabled=False):  # kernel inputs must stay fp32
            return self._forward_sycl_fp32(x, sh, weight)

    def _forward_sycl_fp32(self, x, sh, weight):
        E = x.shape[0]
        xp = torch.cat([x.float(), x.new_zeros(E, 1, dtype=torch.float32)], 1)
        sh = sh.float()
        out = torch.zeros(E, self.irreps_out.dim, device=x.device, dtype=torch.float32)
        woff = 0
        for io, meta in enumerate(self.g_meta):
            if meta is None:
                continue
            P, k0, K, wmul, d3 = meta
            A = (sh @ getattr(self, f'cg{io}')).view(E, P * self.m1max, d3)
            _sycl_ext().fused_tp_group(xp, A, weight[:, woff:woff + K * wmul], self.xidx32[k0:k0 + K].contiguous(),
                                       self.kj32[k0:k0 + K].contiguous(), out, self.out_off[io], wmul)
            woff += K * wmul
        return out

    def scatter_forward(self, node_x, sh, weight, idx_in, idx_out, scale, out, div):
        """Fused gather(idx_in) + TP + scale + scatter-add(idx_out) into `out` (and neighbour count into `div`)."""
        with torch.autocast(device_type=node_x.device.type, enabled=False):
            node_x = node_x.float().contiguous()
            sh = sh.float().contiguous()
            woff, first = 0, div
            for io, meta in enumerate(self.g_meta):
                if meta is None:
                    continue
                P, k0, K, wmul, d3 = meta
                _sycl_ext().fused_tp_scatter_group(
                    node_x, sh, getattr(self, f'cg{io}'), weight[:, woff:woff + K * wmul], self.xidx32[k0:k0 + K],
                    self.kj32[k0:k0 + K], idx_in, idx_out, scale, out, first, self.out_off[io], wmul, d3)
                first = None  # count each edge once
                woff += K * wmul

    def forward(self, x, sh, weight):
        if self.use_sycl:
            return self._forward_sycl(x, sh, weight)
        E = x.shape[0]
        xp = torch.cat([x, x.new_zeros(E, 1)], 1)
        outs, woff = [], 0
        for io, meta in enumerate(self.g_meta):
            if meta is None:
                outs.append(x.new_zeros(E, self.irreps_out[io].dim))
                continue
            P, k0, K, wmul, d3 = meta
            A = (sh @ getattr(self, f'cg{io}')).view(E, P * self.m1max, d3)  # shared-weight GEMM, no per-channel copy
            Xb = xp.index_select(1, getattr(self, f'bidx{io}')).view(E, K, P * self.m1max)
            y = torch.bmm(Xb, A)  # [E, K, d3]; block-diagonal X selects each path's own A block
            Wg = weight[:, woff:woff + K * wmul].view(E, K, wmul)
            woff += K * wmul
            outs.append(torch.bmm(y.transpose(1, 2), Wg).transpose(1, 2).reshape(E, wmul * d3))  # W read contiguously
        return torch.cat(outs, 1)


def fuse_layer(layer):
    """Replace layer.tp by FusedTP (in place) and permute the weight-generating MLP accordingly."""
    tp = layer.tp
    if not supports(tp):
        return False
    f = FusedTP(tp)
    fcs = layer.fc if isinstance(layer.fc, nn.ModuleList) else [layer.fc]
    with torch.no_grad():
        for fc in fcs:
            last = fc[-1]
            last.weight.copy_(last.weight[f.weight_perm.to(last.weight.device)])
            if last.bias is not None:
                last.bias.copy_(last.bias[f.weight_perm.to(last.bias.device)])
    layer.tp = f.to(last.weight.device)
    return True


def fuse_model(model):
    from models.tensor_layers import TensorProductConvLayer
    n = 0
    for m in model.modules():
        if isinstance(m, TensorProductConvLayer) and not m.depthwise:
            n += fuse_layer(m)
    return n
