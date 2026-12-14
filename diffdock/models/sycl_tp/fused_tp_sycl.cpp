// Fused e3nn tensor-product kernel for Intel XPU (SYCL), bound to PyTorch through pybind11.
//
// For one output irrep group (K = total (path,u) rows, P paths, m1max, d3, wmul), per edge e:
//   y[k, m]   = sum_{m1<m1max} xp[e, xidx[k, m1]] * A[e, kj[k]*m1max + m1, m]     (CG contraction)
//   out[e, off + w*d3 + m] = sum_k W[e, k, w] * y[k, m]                           (weight contraction)
// One work-group per edge: y is built once in local memory, then each lane streams W[e, :, w]
// coalesced across w and accumulates d3 outputs. The per-edge weight tensor is read exactly once and
// neither the expanded CG tensor nor y ever touches global memory.
#include <torch/extension.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

namespace {

constexpr int kMaxD3 = 5;

template <typename WT>
inline float to_f(WT v) { return static_cast<float>(v); }

template <typename WT>
void launch(const float* xp, const float* A, const WT* W, const int* xidx, const int* kj, float* out,
            int64_t E, int K, int P, int m1max, int d3, int wmul, int64_t xp_stride, int64_t W_stride,
            int64_t out_stride, int out_off, int lsz) {
  auto& q = c10::xpu::getCurrentXPUStream().queue();
  const int64_t A_stride = static_cast<int64_t>(P) * m1max * d3;
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> ylm(sycl::range<1>(static_cast<size_t>(K) * d3), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(E) * lsz, lsz), [=](sycl::nd_item<1> it) {
      const int64_t e = it.get_group(0);
      const int lid = it.get_local_id(0);
      const float* xe = xp + e * xp_stride;
      const float* Ae = A + e * A_stride;
      for (int r = lid; r < K * d3; r += lsz) {
        const int k = r / d3, m = r - k * d3;
        const float* Ak = Ae + static_cast<int64_t>(kj[k]) * m1max * d3 + m;
        float s = 0.f;
        for (int m1 = 0; m1 < m1max; ++m1) s += xe[xidx[k * m1max + m1]] * Ak[m1 * d3];
        ylm[r] = s;
      }
      sycl::group_barrier(it.get_group());
      const WT* We = W + e * W_stride;
      for (int w = lid; w < wmul; w += lsz) {
        float acc[kMaxD3];
#pragma unroll
        for (int m = 0; m < kMaxD3; ++m) acc[m] = 0.f;
        for (int k = 0; k < K; ++k) {
          const float wv = to_f<WT>(We[static_cast<int64_t>(k) * wmul + w]);
#pragma unroll
          for (int m = 0; m < kMaxD3; ++m)
            if (m < d3) acc[m] += wv * ylm[k * d3 + m];
        }
        float* o = out + e * out_stride + out_off + w * d3;
#pragma unroll
        for (int m = 0; m < kMaxD3; ++m)
          if (m < d3) o[m] = acc[m];
      }
    });
  });
}


constexpr int kMaxSh = 16;

// v2: same contraction as launch(), but additionally fuses
//   * the gather  xe = node_x[idx_in[e]]            (no [E, in_dim] edge tensor),
//   * A = sh @ cg  computed on the fly              (no [E, P*m1max*d3] tensor, no GEMM launch),
//   * the per-edge scale (edge_weight) and the scatter-add into out[idx_out[e]] (float atomics),
//   * the neighbour count div[idx_out[e]] += 1       (only when div != nullptr).
template <typename WT>
void launch_sc(const float* nx, const float* sh, const float* cg, const WT* W, const int* xidx, const int* kj,
               const int64_t* idx_in, const int64_t* idx_out, const float* scale, float* out, float* div,
               int64_t E, int K, int P, int m1max, int d3, int wmul, int in_dim, int sh_dim, int64_t nx_stride,
               int64_t sh_stride, int64_t W_stride, int64_t out_stride, int64_t scale_stride, int out_off, int lsz) {
  auto& q = c10::xpu::getCurrentXPUStream().queue();
  const int64_t cg_stride = static_cast<int64_t>(P) * m1max * d3;
  using aref = sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                sycl::access::address_space::global_space>;
  const int a_len = P * m1max * d3;
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> ylm(sycl::range<1>(static_cast<size_t>(K) * d3), h);
    sycl::local_accessor<float, 1> xl(sycl::range<1>(static_cast<size_t>(in_dim)), h);
    sycl::local_accessor<float, 1> al(sycl::range<1>(static_cast<size_t>(a_len)), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(E) * lsz, lsz), [=](sycl::nd_item<1> it) {
      const int64_t e = it.get_group(0);
      const int lid = it.get_local_id(0);
      const float* xe = nx + idx_in[e] * nx_stride;
      float she[kMaxSh];
      for (int s = 0; s < sh_dim; ++s) she[s] = sh[e * sh_stride + s];
      // stage the gathered node row (coalesced) and A = sh @ cg once per edge
      for (int i = lid; i < in_dim; i += lsz) xl[i] = xe[i];
      for (int c = lid; c < a_len; c += lsz) {
        float a = 0.f;
        for (int s = 0; s < sh_dim; ++s) a += she[s] * cg[s * cg_stride + c];
        al[c] = a;
      }
      sycl::group_barrier(it.get_group());
      for (int r = lid; r < K * d3; r += lsz) {
        const int k = r / d3, m = r - k * d3;
        const int abase = kj[k] * m1max * d3 + m;
        float acc = 0.f;
        for (int m1 = 0; m1 < m1max; ++m1) {
          const int xi = xidx[k * m1max + m1];
          if (xi < in_dim) acc += xl[xi] * al[abase + m1 * d3];
        }
        ylm[r] = acc;
      }
      sycl::group_barrier(it.get_group());
      const int64_t dst = idx_out[e];
      const float sc = scale ? scale[e * scale_stride] : 1.f;
      const WT* We = W + e * W_stride;
      float* orow = out + dst * out_stride + out_off;
      for (int w = lid; w < wmul; w += lsz) {
        float acc[kMaxD3];
#pragma unroll
        for (int m = 0; m < kMaxD3; ++m) acc[m] = 0.f;
        for (int k = 0; k < K; ++k) {
          const float wv = to_f<WT>(We[static_cast<int64_t>(k) * wmul + w]);
#pragma unroll
          for (int m = 0; m < kMaxD3; ++m)
            if (m < d3) acc[m] += wv * ylm[k * d3 + m];
        }
#pragma unroll
        for (int m = 0; m < kMaxD3; ++m)
          if (m < d3) aref(orow[w * d3 + m]).fetch_add(acc[m] * sc);
      }
      if (div != nullptr && lid == 0) aref(div[dst]).fetch_add(1.f);
    });
  });
}


// A[e, j] = relu(A[e, j] + PQ[src[e], j] + PQ[dst[e], H + j]) in place (A f32 or bf16, PQ f32 [N, >=2H]).
template <typename AT>
void launch_gar(AT* A, const float* PQ, const int64_t* src, const int64_t* dst, int64_t E, int H, int64_t pq_stride) {
  auto& q = c10::xpu::getCurrentXPUStream().queue();
  const int64_t total = E * H;
  const int64_t lsz = 256;
  q.parallel_for(sycl::nd_range<1>(static_cast<size_t>((total + lsz - 1) / lsz * lsz), lsz), [=](sycl::nd_item<1> it) {
    const int64_t i = it.get_global_id(0);
    if (i >= total) return;
    const int64_t e = i / H;
    const int j = static_cast<int>(i - e * H);
    const float v = static_cast<float>(A[i]) + PQ[src[e] * pq_stride + j] + PQ[dst[e] * pq_stride + H + j];
    A[i] = static_cast<AT>(v > 0.f ? v : 0.f);
  });
}

}  // namespace

// xp [E, in_dim+1] f32, A [E, P*m1max, d3] f32, W [E, *] (row stride W.stride(0), f32/bf16),
// xidx [K, m1max] i32, kj [K] i32, out [E, out_dim] f32 (written at column out_off).
void fused_tp_group(const at::Tensor& xp, const at::Tensor& A, const at::Tensor& W, const at::Tensor& xidx,
                    const at::Tensor& kj, at::Tensor& out, int64_t out_off, int64_t wmul) {
  TORCH_CHECK(xp.is_xpu() && A.is_xpu() && W.is_xpu() && out.is_xpu(), "tensors must be on XPU");
  TORCH_CHECK(xp.scalar_type() == at::kFloat && A.scalar_type() == at::kFloat && out.scalar_type() == at::kFloat,
              "xp, A, out must be float32");
  TORCH_CHECK(xp.stride(1) == 1 && W.stride(1) == 1 && out.stride(1) == 1 && A.is_contiguous(), "bad layout");
  const int64_t E = xp.size(0);
  const int K = xidx.size(0), m1max = xidx.size(1), d3 = A.size(2);
  const int P = A.size(1) / m1max;
  TORCH_CHECK(d3 <= kMaxD3, "d3 > ", kMaxD3, " not supported (raise kMaxD3)");
  if (E == 0) return;
  int lsz = ((static_cast<int>(wmul) + 15) / 16) * 16;
  lsz = lsz < 16 ? 16 : (lsz > 64 ? 64 : lsz);
  const int* xi = xidx.data_ptr<int>();
  const int* kjp = kj.data_ptr<int>();
  if (W.scalar_type() == at::kFloat) {
    launch<float>(xp.data_ptr<float>(), A.data_ptr<float>(), W.data_ptr<float>(), xi, kjp, out.data_ptr<float>(), E,
                  K, P, m1max, d3, wmul, xp.stride(0), W.stride(0), out.stride(0), out_off, lsz);
  } else if (W.scalar_type() == at::kBFloat16) {
    launch<sycl::ext::oneapi::bfloat16>(
        xp.data_ptr<float>(), A.data_ptr<float>(), reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(W.data_ptr()),
        xi, kjp, out.data_ptr<float>(), E, K, P, m1max, d3, wmul, xp.stride(0), W.stride(0), out.stride(0), out_off,
        lsz);
  } else {
    TORCH_CHECK(false, "W must be float32 or bfloat16");
  }
}

// node_x [N, in_dim] f32; sh [E, sh_dim] f32; cg [sh_dim, P*m1max*d3] f32; W [E, *] f32/bf16;
// xidx [K, m1max] i32 (value in_dim = padding); kj [K] i32; idx_in/idx_out [E] i64;
// scale [E(,1)] f32 or None; out [N_out, out_dim] f32 (atomically accumulated); div [N_out] f32 or None.
void fused_tp_scatter_group(const at::Tensor& node_x, const at::Tensor& sh, const at::Tensor& cg, const at::Tensor& W,
                            const at::Tensor& xidx, const at::Tensor& kj, const at::Tensor& idx_in,
                            const at::Tensor& idx_out, const std::optional<at::Tensor>& scale, at::Tensor& out,
                            const std::optional<at::Tensor>& div, int64_t out_off, int64_t wmul, int64_t d3) {
  TORCH_CHECK(node_x.is_xpu() && sh.is_xpu() && W.is_xpu() && out.is_xpu(), "tensors must be on XPU");
  TORCH_CHECK(node_x.scalar_type() == at::kFloat && sh.scalar_type() == at::kFloat && cg.scalar_type() == at::kFloat &&
                  out.scalar_type() == at::kFloat, "node_x, sh, cg, out must be float32");
  TORCH_CHECK(idx_in.scalar_type() == at::kLong && idx_out.scalar_type() == at::kLong, "indices must be int64");
  TORCH_CHECK(node_x.stride(1) == 1 && sh.stride(1) == 1 && W.stride(1) == 1 && out.stride(1) == 1 &&
                  cg.is_contiguous() && idx_in.stride(0) == 1 && idx_out.stride(0) == 1, "bad layout");
  TORCH_CHECK(d3 <= kMaxD3, "d3 > ", kMaxD3, " not supported (raise kMaxD3)");
  TORCH_CHECK(sh.size(1) <= kMaxSh, "sh_dim > ", kMaxSh, " not supported");
  const int64_t E = idx_in.size(0);
  if (E == 0) return;
  const int K = xidx.size(0), m1max = xidx.size(1);
  const int P = cg.size(1) / (m1max * d3);
  const int in_dim = node_x.size(1), sh_dim = sh.size(1);
  const float* sc = nullptr;
  int64_t sc_stride = 1;
  if (scale.has_value() && scale->defined()) {
    TORCH_CHECK(scale->scalar_type() == at::kFloat && scale->size(0) == E, "scale must be float32 [E(,1)]");
    sc = scale->data_ptr<float>();
    sc_stride = scale->stride(0);
  }
  float* dv = (div.has_value() && div->defined()) ? div->data_ptr<float>() : nullptr;
  int lsz = ((static_cast<int>(wmul) + 15) / 16) * 16;
  lsz = lsz < 16 ? 16 : (lsz > 64 ? 64 : lsz);
  if (W.scalar_type() == at::kFloat) {
    launch_sc<float>(node_x.data_ptr<float>(), sh.data_ptr<float>(), cg.data_ptr<float>(), W.data_ptr<float>(),
                     xidx.data_ptr<int>(), kj.data_ptr<int>(), idx_in.data_ptr<int64_t>(),
                     idx_out.data_ptr<int64_t>(), sc, out.data_ptr<float>(), dv, E, K, P, m1max, d3, wmul, in_dim,
                     sh_dim, node_x.stride(0), sh.stride(0), W.stride(0), out.stride(0), sc_stride, out_off, lsz);
  } else if (W.scalar_type() == at::kBFloat16) {
    launch_sc<sycl::ext::oneapi::bfloat16>(
        node_x.data_ptr<float>(), sh.data_ptr<float>(), cg.data_ptr<float>(),
        reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(W.data_ptr()), xidx.data_ptr<int>(), kj.data_ptr<int>(),
        idx_in.data_ptr<int64_t>(), idx_out.data_ptr<int64_t>(), sc, out.data_ptr<float>(), dv, E, K, P, m1max, d3,
        wmul, in_dim, sh_dim, node_x.stride(0), sh.stride(0), W.stride(0), out.stride(0), sc_stride, out_off, lsz);
  } else {
    TORCH_CHECK(false, "W must be float32 or bfloat16");
  }
}

void gather_add_relu_(at::Tensor& A, const at::Tensor& PQ, const at::Tensor& src, const at::Tensor& dst) {
  TORCH_CHECK(A.is_xpu() && PQ.is_xpu() && A.is_contiguous() && PQ.stride(1) == 1, "bad layout");
  TORCH_CHECK(PQ.scalar_type() == at::kFloat && src.scalar_type() == at::kLong && dst.scalar_type() == at::kLong,
              "PQ must be f32 and indices int64");
  TORCH_CHECK(src.stride(0) == 1 && dst.stride(0) == 1 && src.size(0) == A.size(0), "bad index layout");
  const int64_t E = A.size(0);
  const int H = A.size(1);
  TORCH_CHECK(PQ.size(1) >= 2 * H, "PQ too narrow");
  if (E == 0) return;
  if (A.scalar_type() == at::kFloat) {
    launch_gar<float>(A.data_ptr<float>(), PQ.data_ptr<float>(), src.data_ptr<int64_t>(), dst.data_ptr<int64_t>(), E, H,
                      PQ.stride(0));
  } else if (A.scalar_type() == at::kBFloat16) {
    launch_gar<sycl::ext::oneapi::bfloat16>(reinterpret_cast<sycl::ext::oneapi::bfloat16*>(A.data_ptr()),
                                            PQ.data_ptr<float>(), src.data_ptr<int64_t>(), dst.data_ptr<int64_t>(), E,
                                            H, PQ.stride(0));
  } else {
    TORCH_CHECK(false, "A must be float32 or bfloat16");
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_tp_scatter_group", &fused_tp_scatter_group,
        "gather + CG + weight contraction + scale + scatter-add for one output irrep group (SYCL)");
  m.def("gather_add_relu_", &gather_add_relu_, "A = relu(A + PQ[src,:H] + PQ[dst,H:2H]) in place (SYCL)");
  m.def("fused_tp_group", &fused_tp_group, "fused CG + weight contraction for one output irrep group (SYCL)");
}
