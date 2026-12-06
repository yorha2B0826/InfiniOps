#ifndef INFINI_OPS_NINETOOTHED_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_SILU_AND_MUL_H_

#include <cassert>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

#include "base/silu_and_mul.h"
#include "data_type.h"
#include "ninetoothed/tensor.h"
#include "silu_and_mul/infini_ops_ninetoothed_silu_and_mul.h"

namespace infini::ops {

namespace detail {

class NineToothedSiluAndMulBase : public SiluAndMul {
 public:
  using SiluAndMul::SiluAndMul;
  using SiluAndMul::operator();

  static bool supports(const Tensor input, Tensor out) {
    return input.IsContiguous() && out.IsContiguous() &&
           input.dtype() == out.dtype() &&
           ninetoothed::DataTypeIndex(input.dtype()) >= 0 &&
           out.ndim() >= 1 && out.size(-1) > 0 &&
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

    const std::size_t elem_size =
        (input.dtype() == DataType::kFloat32) ? 4 : 2;
    const std::uint64_t H = static_cast<std::uint64_t>(hidden_size_);
    const std::uint64_t M = static_cast<std::uint64_t>(output_size_ / H);

    std::uint64_t shape2[2] = {M, H};
    std::int64_t in_stride2[2] = {static_cast<std::int64_t>(2 * H), 1};
    std::int64_t out_stride2[2] = {static_cast<std::int64_t>(H), 1};

    void* gate_p = const_cast<void*>(input.data());
    void* up_p = static_cast<void*>(
        static_cast<char*>(gate_p) + H * elem_size);
    void* out_p = const_cast<void*>(out.data());

    ninetoothed::Tensor t_gate(gate_p, shape2, in_stride2);
    ninetoothed::Tensor t_up(up_p, shape2, in_stride2);
    ninetoothed::Tensor t_out(out_p, shape2, out_stride2);

    auto rc = launch_infini_ops_ninetoothed_silu_and_mul(
        static_cast<NineToothedStream>(stream_), t_gate, t_up, t_out,
        dtype_index);
    assert(rc == 0 && "NineToothed `SiluAndMul` launch failed");
  }
};

template <>
struct PreferNineToothedDefault<SiluAndMul, Device::Type::kMetax>
    : std::true_type {};

template <>
struct PreferNineToothedDefault<SiluAndMul, Device::Type::kNvidia>
    : std::true_type {};

}  // namespace detail

#if defined(WITH_NVIDIA)
template <>
class Operator<SiluAndMul, Device::Type::kNvidia, 9>
    : public detail::NineToothedSiluAndMulBase {
 public:
  using detail::NineToothedSiluAndMulBase::NineToothedSiluAndMulBase;
  using detail::NineToothedSiluAndMulBase::operator();
};
#endif

#if defined(WITH_METAX)
template <>
class Operator<SiluAndMul, Device::Type::kMetax, 9>
    : public detail::NineToothedSiluAndMulBase {
 public:
  using detail::NineToothedSiluAndMulBase::NineToothedSiluAndMulBase;
  using detail::NineToothedSiluAndMulBase::operator();
};
#endif

}  // namespace infini::ops

#endif
