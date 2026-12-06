#ifndef INFINI_OPS_NINETOOTHED_FUSED_GATED_DELTA_NET_GATING_H_
#define INFINI_OPS_NINETOOTHED_FUSED_GATED_DELTA_NET_GATING_H_

#include <cassert>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

#include "base/fused_gated_delta_net_gating.h"
#include "data_type.h"
#include "fused_gated_delta_net_gating/infini_ops_ninetoothed_fused_gdn_gating.h"
#include "ninetoothed/tensor.h"

namespace infini::ops {

namespace detail {

class NineToothedFusedGatedDeltaNetGatingBase
    : public FusedGatedDeltaNetGating {
 public:
  using FusedGatedDeltaNetGating::FusedGatedDeltaNetGating;
  using FusedGatedDeltaNetGating::operator();

  static bool supports(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias,
                       float /*beta*/, float /*threshold*/, Tensor g,
                       Tensor beta_output) {
    return a.ndim() == 3 && a.size(0) == 1 &&
           ninetoothed::DataTypeIndex(a.dtype()) >= 0 &&
           b.dtype() == a.dtype() && A_log.dtype() == a.dtype() &&
           dt_bias.dtype() == a.dtype() && g.dtype() == DataType::kFloat32 &&
           beta_output.dtype() == DataType::kFloat32;
  }

  void operator()(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias,
                  float beta, float threshold, Tensor g,
                  Tensor beta_output) const override {
    if (total_ == 0) return;

    {
      CUcontext ctx = nullptr;
      if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
        cudaFree(nullptr);
      }
    }

    const int dtype_index = ninetoothed::DataTypeIndex(a.dtype());
    assert(dtype_index >= 0);

    const std::uint64_t M = static_cast<std::uint64_t>(a.size(1));
    const std::uint64_t H = static_cast<std::uint64_t>(a.size(2));
    std::uint64_t shape2[2] = {M, H};
    std::int64_t a_st[2] = {a.stride(1), a.stride(2)};
    std::int64_t b_st[2] = {b.stride(1), b.stride(2)};
    std::int64_t al_st[2] = {0, A_log.stride(0)};
    std::int64_t db_st[2] = {0, dt_bias.stride(0)};
    std::int64_t g_st[2] = {g.stride(1), g.stride(2)};
    std::int64_t bo_st[2] = {beta_output.stride(1), beta_output.stride(2)};

    double beta_d = static_cast<double>(beta);
    double thresh_d = static_cast<double>(threshold);
    std::uint64_t empty_sh[1] = {};
    std::int64_t empty_st[1] = {};

    void* al_p = const_cast<void*>(A_log.data());
    void* a_p = const_cast<void*>(a.data());
    void* b_p = const_cast<void*>(b.data());
    void* db_p = const_cast<void*>(dt_bias.data());
    void* g_p = const_cast<void*>(g.data());
    void* bo_p = const_cast<void*>(beta_output.data());

    ninetoothed::Tensor t_al(al_p, shape2, al_st);
    ninetoothed::Tensor t_a(a_p, shape2, a_st);
    ninetoothed::Tensor t_b(b_p, shape2, b_st);
    ninetoothed::Tensor t_db(db_p, shape2, db_st);
    ninetoothed::Tensor t_beta(beta_d, empty_sh, empty_st);
    ninetoothed::Tensor t_thresh(thresh_d, empty_sh, empty_st);
    ninetoothed::Tensor t_g(g_p, shape2, g_st);
    ninetoothed::Tensor t_bo(bo_p, shape2, bo_st);

    auto rc = launch_infini_ops_ninetoothed_fused_gdn_gating(
        static_cast<NineToothedStream>(stream_), t_al, t_a, t_b, t_db, t_beta,
        t_thresh, t_g, t_bo, dtype_index);
    assert(rc == 0 && "NineToothed `FusedGatedDeltaNetGating` launch failed");
  }
};

// Native FusedGatedDeltaNetGating is faster by ~0.57 ms/token on C500 Decode and uses exact log1pf;
// keep NineToothed impl 9 available for explicit selection without overriding default dispatch.

}  // namespace detail

#if defined(WITH_NVIDIA)
template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kNvidia, 9>
    : public detail::NineToothedFusedGatedDeltaNetGatingBase {
 public:
  using detail::NineToothedFusedGatedDeltaNetGatingBase::
      NineToothedFusedGatedDeltaNetGatingBase;
  using detail::NineToothedFusedGatedDeltaNetGatingBase::operator();
};
#endif

#if defined(WITH_METAX)
template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kMetax, 9>
    : public detail::NineToothedFusedGatedDeltaNetGatingBase {
 public:
  using detail::NineToothedFusedGatedDeltaNetGatingBase::
      NineToothedFusedGatedDeltaNetGatingBase;
  using detail::NineToothedFusedGatedDeltaNetGatingBase::operator();
};
#endif

}  // namespace infini::ops

#endif
