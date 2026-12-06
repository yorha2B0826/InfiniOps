#ifndef INFINI_OPS_NINETOOTHED_MUL_H_
#define INFINI_OPS_NINETOOTHED_MUL_H_

#include <cassert>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

#include "base/mul.h"
#include "data_type.h"
#include "mul/infini_ops_ninetoothed_mul.h"
#include "ninetoothed/tensor.h"

namespace infini::ops {

namespace detail {

class NineToothedMulBase : public Mul {
 public:
  using Mul::Mul;
  using Mul::operator();

  static bool supports(const Tensor input, const Tensor other, Tensor out) {
    return input.shape() == out.shape() && other.shape() == out.shape() &&
           input.IsContiguous() && other.IsContiguous() && out.IsContiguous() &&
           input.dtype() == other.dtype() && input.dtype() == out.dtype() &&
           ninetoothed::DataTypeIndex(input.dtype()) >= 0 &&
           out.numel() <= 65536;
  }

  static bool supports(const Tensor /*input*/, const double /*other*/,
                       Tensor /*out*/) {
    return false;
  }

  void operator()(const Tensor input, const Tensor other,
                  Tensor out) const override {
    if (output_size_ == 0) return;

    {
      CUcontext ctx = nullptr;
      if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
        cudaFree(nullptr);
      }
    }

    const int dtype_index = ninetoothed::DataTypeIndex(input.dtype());
    assert(dtype_index >= 0);

    std::uint64_t shape1[1] = {static_cast<std::uint64_t>(output_size_)};
    std::int64_t stride1[1] = {1};
    void* a_p = const_cast<void*>(input.data());
    void* b_p = const_cast<void*>(other.data());
    void* out_p = const_cast<void*>(out.data());
    ninetoothed::Tensor t_a(a_p, shape1, stride1);
    ninetoothed::Tensor t_b(b_p, shape1, stride1);
    ninetoothed::Tensor t_out(out_p, shape1, stride1);

    auto rc = launch_infini_ops_ninetoothed_mul(
        static_cast<NineToothedStream>(stream_), t_a, t_b, t_out, dtype_index);
    assert(rc == 0 && "NineToothed `Mul` launch failed");
  }
};

template <>
struct PreferNineToothedDefault<Mul, Device::Type::kMetax>
    : std::true_type {};

template <>
struct PreferNineToothedDefault<Mul, Device::Type::kNvidia>
    : std::true_type {};

}  // namespace detail

#if defined(WITH_NVIDIA)
template <>
class Operator<Mul, Device::Type::kNvidia, 9>
    : public detail::NineToothedMulBase {
 public:
  using detail::NineToothedMulBase::NineToothedMulBase;
  using detail::NineToothedMulBase::operator();
};
#endif

#if defined(WITH_METAX)
template <>
class Operator<Mul, Device::Type::kMetax, 9>
    : public detail::NineToothedMulBase {
 public:
  using detail::NineToothedMulBase::NineToothedMulBase;
  using detail::NineToothedMulBase::operator();
};
#endif

}  // namespace infini::ops

#endif
