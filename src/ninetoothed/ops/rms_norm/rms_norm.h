#ifndef INFINI_OPS_NINETOOTHED_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_RMS_NORM_H_

#include <cassert>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>

#include "base/rms_norm.h"
#include "data_type.h"
#include "ninetoothed/tensor.h"
#include "rms_norm/infini_ops_ninetoothed_rms_norm.h"
#include "rms_norm/infini_ops_ninetoothed_rms_norm_fast_256.h"
#include "rms_norm/infini_ops_ninetoothed_rms_norm_fast_8192.h"

namespace infini::ops {

namespace detail {

class NineToothedRmsNormBase : public RmsNorm {
 public:
  using RmsNorm::RmsNorm;
  using RmsNorm::operator();

  static constexpr std::size_t kFastSmallBlock = 256;
  static constexpr std::size_t kFastLargeBlock = 8192;

  static bool supports(const Tensor input, const Tensor weight, float,
                       Tensor out) {
    return (out.ndim() >= 2 && out.ndim() <= 4) &&
           input.dtype() == out.dtype() && out.dtype() == weight.dtype() &&
           input.shape() == out.shape() && weight.ndim() == 1 &&
           weight.size(-1) == out.size(-1) &&
           ninetoothed::DataTypeIndex(out.dtype()) >= 0;
  }

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    assert(input.dtype() == out.dtype() && out.dtype() == weight.dtype() &&
           "operator `RmsNorm` requires all input and output tensors to have "
           "the same dtype");
    assert(input.shape() == out.shape() &&
           "NineToothed `RmsNorm` requires input and output tensors with the "
           "same shape");
    assert(weight.ndim() == 1 && weight.size(-1) == out.size(-1) &&
           "NineToothed `RmsNorm` requires a 1D weight matching the last "
           "dimension");
    assert(
        (out.ndim() == 2 || out.ndim() == 3 || out.ndim() == 4) &&
        "NineToothed `RmsNorm` currently supports rank-2, rank-3, and rank-4 "
        "tensors");

    {
      CUcontext ctx = nullptr;
      if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
        cudaFree(nullptr);
      }
    }

    const int dtype_index = ninetoothed::DataTypeIndex(out.dtype());
    assert(
        dtype_index >= 0 &&
        "NineToothed `RmsNorm` supports only float16, bfloat16, and float32");

    double eps_value = static_cast<double>(eps);
    std::int64_t num_normalized_elements =
        static_cast<std::int64_t>(out.size(-1));
    std::uint64_t empty_shape[1] = {};
    std::int64_t empty_strides[1] = {};
    ninetoothed::Tensor eps_tensor(eps_value, empty_shape, empty_strides);
    ninetoothed::Tensor num_normalized_elements_tensor(
        num_normalized_elements, empty_shape, empty_strides);

    const std::size_t N = static_cast<std::size_t>(out.size(-1));
    const bool fast_2d_strided =
        (out.ndim() == 2 && input.strides().back() == 1 &&
         out.strides().back() == 1);
    const bool fast_contig = input.IsContiguous() && out.IsContiguous();

    if (N > 0 && N <= kFastLargeBlock && (fast_contig || fast_2d_strided)) {
      const std::uint64_t M =
          fast_contig ? static_cast<std::uint64_t>(out.numel() / N)
                      : static_cast<std::uint64_t>(out.size(0));
      std::uint64_t shape2[2] = {M, static_cast<std::uint64_t>(N)};
      std::int64_t in_stride2[2] = {
          fast_contig ? static_cast<std::int64_t>(N) : input.strides()[0], 1};
      std::int64_t out_stride2[2] = {
          fast_contig ? static_cast<std::int64_t>(N) : out.strides()[0], 1};
      std::int64_t w_stride2[2] = {
          0, weight.strides().empty() ? 1 : weight.strides().back()};

      ninetoothed::Tensor in_t(const_cast<void*>(input.data()), shape2,
                               in_stride2);
      ninetoothed::Tensor w_t(const_cast<void*>(weight.data()), shape2,
                              w_stride2);
      ninetoothed::Tensor out_t(const_cast<void*>(out.data()), shape2,
                                out_stride2);

      int result = 0;
      if (N <= kFastSmallBlock) {
        result = launch_infini_ops_ninetoothed_rms_norm_fast_256(
            static_cast<NineToothedStream>(stream_), in_t, w_t, eps_tensor,
            out_t, num_normalized_elements_tensor, dtype_index);
      } else {
        result = launch_infini_ops_ninetoothed_rms_norm_fast_8192(
            static_cast<NineToothedStream>(stream_), in_t, w_t, eps_tensor,
            out_t, num_normalized_elements_tensor, dtype_index);
      }
      assert(result == 0 && "NineToothed `RmsNorm` fast launch failed");
      return;
    }

    std::vector<std::uint64_t> weight_sizes;
    std::vector<std::int64_t> weight_strides;
    weight_sizes.assign(out.shape().begin(), out.shape().end());
    weight_strides.assign(out.ndim(), 0);
    weight_strides.back() =
        weight.strides().empty() ? 1 : weight.strides().back();

    ninetoothed::Tensor input_tensor(input);
    ninetoothed::Tensor weight_tensor(const_cast<void*>(weight.data()),
                                      weight_sizes.data(),
                                      weight_strides.data());
    ninetoothed::Tensor out_tensor(out);

    auto result = launch_infini_ops_ninetoothed_rms_norm(
        static_cast<NineToothedStream>(stream_), input_tensor, weight_tensor,
        eps_tensor, out_tensor, num_normalized_elements_tensor,
        static_cast<int>(out.ndim()), 1, dtype_index, dtype_index, dtype_index);

    assert(result == 0 && "NineToothed `RmsNorm` launch failed");
  }
};

template <>
struct PreferNineToothedDefault<RmsNorm, Device::Type::kMetax>
    : std::true_type {};

template <>
struct PreferNineToothedDefault<RmsNorm, Device::Type::kNvidia>
    : std::true_type {};

}  // namespace detail

#if defined(WITH_NVIDIA)
template <>
class Operator<RmsNorm, Device::Type::kNvidia, 9>
    : public detail::NineToothedRmsNormBase {
 public:
  using detail::NineToothedRmsNormBase::NineToothedRmsNormBase;
  using detail::NineToothedRmsNormBase::operator();
};
#endif

#if defined(WITH_METAX)
template <>
class Operator<RmsNorm, Device::Type::kMetax, 9>
    : public detail::NineToothedRmsNormBase {
 public:
  using detail::NineToothedRmsNormBase::NineToothedRmsNormBase;
  using detail::NineToothedRmsNormBase::operator();
};
#endif

}  // namespace infini::ops

#endif
