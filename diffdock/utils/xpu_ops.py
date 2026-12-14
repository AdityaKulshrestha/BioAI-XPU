"""Pure-PyTorch replacements for torch_scatter / torch_cluster (no XPU builds exist).

Semantics follow torch_cluster: radius() returns [2, E] = (index into y, index into x),
radius_graph()/knn_graph() return edges flipped for flow='source_to_target'.
"""
import os
import torch
from torch_geometric.utils import scatter as _pyg_scatter

_NOSYNC = os.environ.get("DD_NOSYNC", "0") == "1"


def scatter(src, index, dim=0, dim_size=None, reduce="sum"):
    return _pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)


def scatter_mean(src, index, dim=0, dim_size=None):
    return _pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce="mean")


def _pairwise(x, y, batch_x, batch_y):
    d = torch.cdist(y.float(), x.float())
    if batch_x is not None or batch_y is not None:
        bx = batch_x if batch_x is not None else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        by = batch_y if batch_y is not None else torch.zeros(y.size(0), dtype=torch.long, device=y.device)
        d = d.masked_fill(by[:, None] != bx[None, :], float("inf"))
    return d


def _select(d, k, valid, drop_self=False):
    k = min(k, d.size(1))
    vals, cols = torch.topk(d, k, dim=1, largest=False)
    ok = valid(vals)
    if _NOSYNC:
        # one nonzero (one host sync) instead of two boolean-mask indexings; self-loops dropped before compaction
        if drop_self:
            ok = ok & (cols != torch.arange(d.size(0), device=d.device)[:, None])
        r, c = torch.nonzero(ok, as_tuple=True)
        return torch.stack([r, cols[r, c]], dim=0)
    rows = torch.arange(d.size(0), device=d.device)[:, None].expand_as(cols)
    return torch.stack([rows[ok], cols[ok]], dim=0)


def radius(x, y, r, batch_x=None, batch_y=None, max_num_neighbors=32, _drop_self=False):
    if x.size(0) == 0 or y.size(0) == 0:
        return torch.empty(2, 0, dtype=torch.long, device=x.device)
    d = _pairwise(x, y, batch_x, batch_y)
    # torch_cluster keeps the first max_num_neighbors by index, not the nearest
    idx = torch.arange(x.size(0), device=x.device, dtype=torch.float32).expand_as(d)
    key = torch.where(d <= r, idx, torch.full_like(d, float("inf")))
    return _select(key, max_num_neighbors, torch.isfinite, _drop_self)


def knn(x, y, k, batch_x=None, batch_y=None, _drop_self=False):
    if x.size(0) == 0 or y.size(0) == 0:
        return torch.empty(2, 0, dtype=torch.long, device=x.device)
    d = _pairwise(x, y, batch_x, batch_y)
    return _select(d, k, torch.isfinite, _drop_self)


def _finish(edge_index, loop, flow):
    row, col = edge_index
    if flow == "source_to_target":
        row, col = col, row
    if not loop:
        mask = row != col
        row, col = row[mask], col[mask]
    return torch.stack([row, col], dim=0)


def radius_graph(x, r, batch=None, loop=False, max_num_neighbors=32, flow="source_to_target"):
    ei = radius(x, x, r, batch, batch, max_num_neighbors if loop else max_num_neighbors + 1, _NOSYNC and not loop)
    return _finish(ei, loop or _NOSYNC, flow)


def knn_graph(x, k, batch=None, loop=False, flow="source_to_target"):
    ei = knn(x, x, k if loop else k + 1, batch, batch, _NOSYNC and not loop)
    return _finish(ei, loop or _NOSYNC, flow)
