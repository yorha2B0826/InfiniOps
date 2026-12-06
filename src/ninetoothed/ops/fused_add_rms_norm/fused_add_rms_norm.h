#ifndef INFINI_OPS_NINETOOTHED_FUSED_ADD_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_FUSED_ADD_RMS_NORM_H_

#include <cassert>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <optional>
#include <vector>

#include "base/fused_add_rms_norm.h"
#include "data_type.h"
#include "fused_add_rms_norm/infini_ops_ninetoothed_fused_add_rms_norm.h"
#include "fused_add_rms_norm/infini_ops_ninetoothed_fused_add_rms_norm_fast.h"
#include "ninetoothed/tensor.h"

namespace infini::ops {

namespace detail {

class NineToothedFusedAddRmsNormBase : public FusedAddRmsNorm {
 public:
  using FusedAddRmsNorm::FusedAddRmsNorm;
  using FusedAddRmsNorm::operator();

  static constexpr std::size_t kFastBlockSize = 8192;

  static bool supports(Tensor input, Tensor residual,
                       const std::optional<Tensor> weight, float) {
    return input.ndim() >= 2 && input.ndim() <= 4 &&
           input.dtype() == residual.dtype() &&
           ninetoothed::DataTypeIndex(input.dtype()) >= 0 &&
           (!weight.has_value() || weight->dtype() == input.dtype());
  }

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight,
                  float epsilon) const override {
    assert((input.ndim() == 2 || input.ndim() == 3 || input.ndim() == 4) &&
           "NineToothed `FusedAddRmsNorm` currently supports rank-2, rank-3, "
           "and rank-4 tensors");

    {
      CUcontext ctx = nullptr;
      if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
        cudaFree(nullptr);
      }
    }

    const int dtype_index = ninetoothed::DataTypeIndex(input.dtype());
    assert(dtype_index >= 0 &&
           "NineToothed `FusedAddRmsNorm` supports only float16, bfloat16, and "
           "float32");

    double eps_value = static_cast<double>(epsilon);
    std::int64_t num_normalized_elements =
        static_cast<std::int64_t>(input.size(-1));
    std::uint64_t empty_shape[1] = {};
    std::int64_t empty_strides[1] = {};
    int32_t has_weight_value = weight.has_value() ? 1 : 0;
    ninetoothed::Tensor has_weight_tensor(has_weight_value, empty_shape,
                                          empty_strides);
    ninetoothed::Tensor eps_tensor(eps_value, empty_shape, empty_strides);
    ninetoothed::Tensor num_normalized_elements_tensor(
        num_normalized_elements, empty_shape, empty_strides);

    // Single-pass register-resident fast path for contiguous tensors with N <= 8192
    if (input.IsContiguous() && residual.IsContiguous() &&
        input.size(-1) > 0 && input.size(-1) <= kFastBlockSize) {
      const std::uint64_t N = static_cast<std::uint64_t>(input.size(-1));
      const std::uint64_t M = static_cast<std::uint64_t>(input.numel() / N);
      std::uint64_t shape2[2] = {M, N};
      std::int64_t stride2[2] = {static_cast<std::int64_t>(N), 1};
      std::int64_t w_stride2[2] = {
          0, weight.has_value()
                 ? (weight->strides().empty() ? 1 : weight->strides().back())
                 : 0};
      void* in_p = const_cast<void*>(input.data());
      void* res_p = const_cast<void*>(residual.data());
      void* w_p = weight.has_value() ? const_cast<void*>(weight->data()) : in_p;

      ninetoothed::Tensor in_t(in_p, shape2, stride2);
      ninetoothed::Tensor res_t(res_p, shape2, stride2);
      ninetoothed::Tensor w_t(w_p, shape2, w_stride2);
      auto result = launch_infini_ops_ninetoothed_fused_add_rms_norm_fast(
          static_cast<NineToothedStream>(stream_), in_t, res_t, w_t,
          has_weight_tensor, eps_tensor, num_normalized_elements_tensor,
          dtype_index);
      assert(result == 0 && "NineToothed `FusedAddRmsNorm` fast launch failed");
      return;
    }

    std::vector<std::uint64_t> weight_sizes(input.shape().begin(),
                                            input.shape().end());
    std::vector<std::int64_t> weight_strides(input.ndim(), 0);
    if (weight.has_value()) {
      weight_strides.back() =
          weight->strides().empty() ? 1 : weight->strides().back();
    }

    ninetoothed::Tensor input_tensor(input);
    ninetoothed::Tensor residual_tensor(residual);
    ninetoothed::Tensor weight_tensor(
        weight.has_value() ? const_cast<void*>(weight->data())
                           : const_cast<void*>(input.data()),
        weight_sizes.data(), weight_strides.data());

    auto result = launch_infini_ops_ninetoothed_fused_add_rms_norm(
        static_cast<NineToothedStream>(stream_), input_tensor, residual_tensor,
        weight_tensor, has_weight_tensor, eps_tensor,
        num_normalized_elements_tensor, static_cast<int>(input.ndim()),
        dtype_index);
    assert(result == 0 && "NineToothed `FusedAddRmsNorm` launch failed");
  }
};

template <>
struct PreferNineToothedDefault<FusedAddRmsNorm, Device::Type::kMetax>
    : std::true_type {};

template <>
struct PreferNineToothedDefault<FusedAddRmsNorm, Device::Type::kNvidia>
    : std::true_type {};

}  // namespace detail

#if defined(WITH_NVIDIA)
template <>
class Operator<FusedAddRmsNorm, Device::Type::kNvidia, 9>
    : public detail::NineToothedFusedAddRmsNormBase {
 public:
  using detail::NineToothedFusedAddRmsNormBase::NineToothedFusedAddRmsNormBase;
  using detail::NineToothedFusedAddRmsNormBase::operator();
};
#endif

#if defined(WITH_METAX)
template <>
class Operator<FusedAddRmsNorm, Device::Type::kMetax, 9>
    : public detail::NineToothedFusedAddRmsNormBase {
 public:
  using detail::NineToothedFusedAddRmsNormBase::NineToothedFusedAddRmsNormBase;
  using detail::NineToothedFusedAddRmsNormBase::operator();
};
#endif

}  // namespace infini::ops

#endif
