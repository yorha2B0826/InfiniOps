#ifndef INFINI_OPS_NINETOOTHED_SILU_H_
#define INFINI_OPS_NINETOOTHED_SILU_H_

#include <cassert>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

#include "base/silu.h"
#include "data_type.h"
#include "ninetoothed/tensor.h"
#include "silu/infini_ops_ninetoothed_silu.h"

namespace infini::ops {

namespace detail {

class NineToothedSiluBase : public Silu {
 public:
  using Silu::Silu;
  using Silu::operator();

  static bool supports(const Tensor input, Tensor out) {
    return input.IsContiguous() && out.IsContiguous() &&
           input.dtype() == out.dtype() &&
           ninetoothed::DataTypeIndex(input.dtype()) >= 0 &&
           out.numel() <= 65536;
  }

  void operator()(const Tensor input, Tensor out) const override {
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
    void* in_p = const_cast<void*>(input.data());
    void* out_p = const_cast<void*>(out.data());
    ninetoothed::Tensor t_in(in_p, shape1, stride1);
    ninetoothed::Tensor t_out(out_p, shape1, stride1);

    auto rc = launch_infini_ops_ninetoothed_silu(
        static_cast<NineToothedStream>(stream_), t_in, t_out, dtype_index);
    assert(rc == 0 && "NineToothed `Silu` launch failed");
  }
};

template <>
struct PreferNineToothedDefault<Silu, Device::Type::kMetax>
    : std::true_type {};

template <>
struct PreferNineToothedDefault<Silu, Device::Type::kNvidia>
    : std::true_type {};

}  // namespace detail

#if defined(WITH_NVIDIA)
template <>
class Operator<Silu, Device::Type::kNvidia, 9>
    : public detail::NineToothedSiluBase {
 public:
  using detail::NineToothedSiluBase::NineToothedSiluBase;
  using detail::NineToothedSiluBase::operator();
};
#endif

#if defined(WITH_METAX)
template <>
class Operator<Silu, Device::Type::kMetax, 9>
    : public detail::NineToothedSiluBase {
 public:
  using detail::NineToothedSiluBase::NineToothedSiluBase;
  using detail::NineToothedSiluBase::operator();
};
#endif

}  // namespace infini::ops

#endif
