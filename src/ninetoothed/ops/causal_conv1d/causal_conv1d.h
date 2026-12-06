#ifndef INFINI_OPS_NINETOOTHED_CAUSAL_CONV1D_H_
#define INFINI_OPS_NINETOOTHED_CAUSAL_CONV1D_H_

#include <cassert>
#include <cstdint>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/causal_conv1d.h"
#include "causal_conv1d/infini_ops_ninetoothed_causal_conv1d_boundary.h"
#include "causal_conv1d/infini_ops_ninetoothed_causal_conv1d_interior.h"
#include "causal_conv1d/infini_ops_ninetoothed_causal_conv1d_step.h"
#include "causal_conv1d/infini_ops_ninetoothed_causal_conv1d_step_indexed.h"
#include "data_type.h"
#include "ninetoothed/tensor.h"
#include "runtime.h"

namespace infini::ops {

namespace detail {

template <Device::Type kDev>
class NineToothedCausalConv1dBase : public CausalConv1d {
 public:
  using CausalConv1d::CausalConv1d;
  using CausalConv1d::operator();

  static bool supports(const Tensor qkv, const Tensor weight,
                       const Tensor conv_state,
                       const std::optional<Tensor> /*bias*/,
                       const std::optional<Tensor> cu_seqlens,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       const Tensor out,
                       const std::optional<Tensor> /*final_conv_state*/) {
    if (ninetoothed::DataTypeIndex(qkv.dtype()) < 0) return false;
    if (weight.ndim() != 3 || weight.size(2) != 4) return false;
    if (conv_state.ndim() != 3 || conv_state.size(2) != 3) return false;
    if (qkv.ndim() != 3 || out.ndim() != 3) return false;
    const size_t requests =
        cu_seqlens ? cu_seqlens->numel() - 1 : qkv.size(0);
    if (requests != 1) return false;
    // Prefill (T >= 4) or zero-sync Decode (T == 1 with GPU state pool indices).
    if (qkv.size(1) >= 4) return true;
    if (qkv.size(1) == 1 && initial_state_indices && final_state_indices &&
        initial_state_indices->dtype() == final_state_indices->dtype() &&
        (initial_state_indices->dtype() == DataType::kInt32 ||
         initial_state_indices->dtype() == DataType::kInt64)) {
      return true;
    }
    return false;
  }

  void operator()(const Tensor qkv, const Tensor weight, Tensor conv_state,
                  const std::optional<Tensor> bias,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_conv_state) const override {
    if (requests_ == 0 || channels_ == 0) return;

    const int dtype_index = ninetoothed::DataTypeIndex(dtype_);
    assert(dtype_index >= 0 &&
           "NineToothed CausalConv1d supports float32, float16, bfloat16");

    const size_t elem_size = ElemSize(dtype_);
    auto stream = static_cast<typename Runtime<kDev>::Stream>(stream_);
    {
      CUcontext ctx = nullptr;
      if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
        cudaFree(nullptr);
      }
    }

    // Zero-sync Decode fast path (T == 1): read slot indices directly on GPU.
    if (tokens_ == 1 && requests_ == 1 && initial_state_indices &&
        final_state_indices &&
        initial_state_indices->dtype() == final_state_indices->dtype()) {
      const int idx_bits =
          (initial_state_indices->dtype() == DataType::kInt64) ? 64 : 32;
      uint64_t c_shape[1] = {static_cast<uint64_t>(channels_)};
      int64_t q_c_stride[1] = {qkv.stride(2)};
      int64_t o_c_stride[1] = {out.stride(2)};
      uint64_t w_shape[2] = {static_cast<uint64_t>(channels_), 4};
      int64_t w_stride[2] = {weight.stride(0), weight.stride(2)};
      int64_t b_c_stride[1] = {bias ? bias->stride(0) : 0};
      uint64_t s_shape[3] = {static_cast<uint64_t>(pool_),
                             static_cast<uint64_t>(channels_), 3};
      int64_t s_stride[3] = {conv_state.stride(0), conv_state.stride(1),
                             conv_state.stride(2)};
      uint64_t idx_shape[1] = {1};
      int64_t idx_stride[1] = {1};
      uint64_t empty_shape[1] = {};
      int64_t empty_strides[1] = {};
      int32_t has_bias_val = bias ? 1 : 0;

      ninetoothed::Tensor xt(const_cast<void*>(qkv.data()), c_shape, q_c_stride);
      ninetoothed::Tensor wt(const_cast<void*>(weight.data()), w_shape, w_stride);
      ninetoothed::Tensor bt(
          bias ? const_cast<void*>(bias->data()) : const_cast<void*>(qkv.data()),
          c_shape, b_c_stride);
      ninetoothed::Tensor hb(has_bias_val, empty_shape, empty_strides);
      ninetoothed::Tensor st(const_cast<void*>(conv_state.data()), s_shape,
                             s_stride);
      ninetoothed::Tensor iidx(
          const_cast<void*>(initial_state_indices->data()), idx_shape,
          idx_stride);
      ninetoothed::Tensor fidx(
          const_cast<void*>(final_state_indices->data()), idx_shape,
          idx_stride);
      ninetoothed::Tensor ot(const_cast<void*>(out.data()), c_shape, o_c_stride);

      int rc = launch_infini_ops_ninetoothed_causal_conv1d_step_indexed(
          static_cast<NineToothedStream>(stream_), xt, wt, bt, hb, st, st, iidx,
          fidx, ot, dtype_index, idx_bits);
      assert(rc == 0 && "NineToothed CausalConv1d indexed step launch failed");
      return;
    }

    int64_t begin = 0;
    int64_t end = static_cast<int64_t>(tokens_);
    if (cu_seqlens) {
      int64_t bounds[2] = {0, 0};
      ReadSmallIndices(*cu_seqlens, bounds, 2, stream);
      begin = bounds[0];
      end = bounds[1];
      if (begin < 0 || end < begin || end > static_cast<int64_t>(tokens_)) {
        return;
      }
    }

    int64_t read_slot = 0;
    if (initial_state_indices) {
      ReadSmallIndices(*initial_state_indices, &read_slot, 1, stream);
    }
    int64_t write_slot = 0;
    if (final_state_indices) {
      ReadSmallIndices(*final_state_indices, &write_slot, 1, stream);
    }
    if (read_slot < 0 || read_slot >= static_cast<int64_t>(pool_) ||
        (final_state_indices &&
         (write_slot < 0 || write_slot >= static_cast<int64_t>(pool_)))) {
      return;
    }

    const int64_t length = end - begin;
    const Tensor& target_state =
        final_state_indices ? conv_state : *final_conv_state;
    const int64_t target_slot = final_state_indices ? write_slot : 0;

    auto* qkv_base = static_cast<char*>(const_cast<void*>(qkv.data()));
    auto* out_base = static_cast<char*>(const_cast<void*>(out.data()));
    auto* w_base = static_cast<char*>(const_cast<void*>(weight.data()));
    auto* s_base = static_cast<char*>(const_cast<void*>(conv_state.data()));
    auto* ts_base = static_cast<char*>(const_cast<void*>(target_state.data()));
    void* bias_ptr = bias ? const_cast<void*>(bias->data())
                          : static_cast<void*>(w_base);
    int32_t has_bias = bias ? 1 : 0;

    const int64_t q_st = qkv.stride(1);
    const int64_t q_sc = qkv.stride(2);
    const int64_t o_st = out.stride(1);
    const int64_t o_sc = out.stride(2);
    const int64_t w_sc = weight.stride(0);
    const int64_t w_sk = weight.stride(2);
    const int64_t s_sb = conv_state.stride(0);
    const int64_t s_sc = conv_state.stride(1);
    const int64_t s_sk = conv_state.stride(2);
    const int64_t ts_sb = target_state.stride(0);
    const int64_t ts_sc = target_state.stride(1);
    const int64_t ts_sk = target_state.stride(2);
    const int64_t b_sc = bias ? bias->stride(0) : 0;

    auto ptr_at = [elem_size](char* base, int64_t elem_offset) -> void* {
      return static_cast<void*>(base + elem_offset * static_cast<int64_t>(elem_size));
    };

    std::uint64_t empty_shape[1] = {};
    std::int64_t empty_strides[1] = {};
    ninetoothed::Tensor has_bias_t(has_bias, empty_shape, empty_strides);

    std::uint64_t c_shape[1] = {static_cast<std::uint64_t>(channels_)};
    std::int64_t q_c_stride[1] = {q_sc};
    std::int64_t o_c_stride[1] = {o_sc};
    std::int64_t w_c_stride[1] = {w_sc};
    std::int64_t s_c_stride[1] = {s_sc};
    std::int64_t ts_c_stride[1] = {ts_sc};
    std::int64_t b_c_stride[1] = {b_sc};

    void* s0_p = ptr_at(s_base, read_slot * s_sb + 0 * s_sk);
    void* s1_p = ptr_at(s_base, read_slot * s_sb + 1 * s_sk);
    void* s2_p = ptr_at(s_base, read_slot * s_sb + 2 * s_sk);
    void* ts0_p = ptr_at(ts_base, target_slot * ts_sb + 0 * ts_sk);
    void* ts1_p = ptr_at(ts_base, target_slot * ts_sb + 1 * ts_sk);
    void* ts2_p = ptr_at(ts_base, target_slot * ts_sb + 2 * ts_sk);

    void* w0_p = ptr_at(w_base, 0 * w_sk);
    void* w1_p = ptr_at(w_base, 1 * w_sk);
    void* w2_p = ptr_at(w_base, 2 * w_sk);
    void* w3_p = ptr_at(w_base, 3 * w_sk);

    if (length == 0) {
      if (s0_p != ts0_p) {
        // Copy 3 state taps if destination differs from source.
        for (int tap = 0; tap < 3; ++tap) {
          void* src_p = ptr_at(s_base, read_slot * s_sb + tap * s_sk);
          void* dst_p = ptr_at(ts_base, target_slot * ts_sb + tap * ts_sk);
          if (s_sc == 1 && ts_sc == 1) {
            Runtime<kDev>::MemcpyAsync(dst_p, src_p, channels_ * elem_size,
                                       Runtime<kDev>::kMemcpyDeviceToDevice,
                                       stream);
          }
        }
      }
      return;
    }

    if (length < 4) {
      // 1..3 steps (includes Decode T=1): fuse conv + state shift per step.
      ninetoothed::Tensor w0_t(w0_p, c_shape, w_c_stride);
      ninetoothed::Tensor w1_t(w1_p, c_shape, w_c_stride);
      ninetoothed::Tensor w2_t(w2_p, c_shape, w_c_stride);
      ninetoothed::Tensor w3_t(w3_p, c_shape, w_c_stride);
      ninetoothed::Tensor bias_t(bias_ptr, c_shape, b_c_stride);
      ninetoothed::Tensor ns0_t(ts0_p, c_shape, ts_c_stride);
      ninetoothed::Tensor ns1_t(ts1_p, c_shape, ts_c_stride);
      ninetoothed::Tensor ns2_t(ts2_p, c_shape, ts_c_stride);

      for (int64_t step = 0; step < length; ++step) {
        ninetoothed::Tensor cs0_t(step == 0 ? s0_p : ts0_p, c_shape,
                                  step == 0 ? s_c_stride : ts_c_stride);
        ninetoothed::Tensor cs1_t(step == 0 ? s1_p : ts1_p, c_shape,
                                  step == 0 ? s_c_stride : ts_c_stride);
        ninetoothed::Tensor cs2_t(step == 0 ? s2_p : ts2_p, c_shape,
                                  step == 0 ? s_c_stride : ts_c_stride);
        ninetoothed::Tensor x_t(ptr_at(qkv_base, (begin + step) * q_st),
                                c_shape, q_c_stride);
        ninetoothed::Tensor o_t(ptr_at(out_base, (begin + step) * o_st),
                                c_shape, o_c_stride);

        int rc = launch_infini_ops_ninetoothed_causal_conv1d_step(
            static_cast<NineToothedStream>(stream_), cs0_t, cs1_t, cs2_t, x_t,
            w0_t, w1_t, w2_t, w3_t, bias_t, has_bias_t, o_t, ns0_t, ns1_t,
            ns2_t, dtype_index);
        assert(rc == 0 && "NineToothed CausalConv1d step launch failed");
      }
      return;
    }

    // Prefill (length >= 4):
    // 1. Interior tokens [3 .. length-1] via 2D tiled kernel (reads qkv only).
    const std::uint64_t n_int = static_cast<std::uint64_t>(length - 3);
    std::uint64_t int_shape[2] = {n_int, static_cast<std::uint64_t>(channels_)};
    std::int64_t q_2d_strides[2] = {q_st, q_sc};
    std::int64_t o_2d_strides[2] = {o_st, o_sc};
    std::int64_t w_2d_strides[2] = {0, w_sc};
    std::int64_t b_2d_strides[2] = {0, b_sc};

    ninetoothed::Tensor ix0(ptr_at(qkv_base, (begin + 0) * q_st), int_shape, q_2d_strides);
    ninetoothed::Tensor ix1(ptr_at(qkv_base, (begin + 1) * q_st), int_shape, q_2d_strides);
    ninetoothed::Tensor ix2(ptr_at(qkv_base, (begin + 2) * q_st), int_shape, q_2d_strides);
    ninetoothed::Tensor ix3(ptr_at(qkv_base, (begin + 3) * q_st), int_shape, q_2d_strides);
    ninetoothed::Tensor iw0(w0_p, int_shape, w_2d_strides);
    ninetoothed::Tensor iw1(w1_p, int_shape, w_2d_strides);
    ninetoothed::Tensor iw2(w2_p, int_shape, w_2d_strides);
    ninetoothed::Tensor iw3(w3_p, int_shape, w_2d_strides);
    ninetoothed::Tensor ib(bias_ptr, int_shape, b_2d_strides);
    ninetoothed::Tensor io(ptr_at(out_base, (begin + 3) * o_st), int_shape, o_2d_strides);

    int rc_int = launch_infini_ops_ninetoothed_causal_conv1d_interior(
        static_cast<NineToothedStream>(stream_), ix0, ix1, ix2, ix3, iw0, iw1,
        iw2, iw3, ib, has_bias_t, io, dtype_index);
    assert(rc_int == 0 && "NineToothed CausalConv1d interior launch failed");

    // 2. Boundary tokens [0, 1, 2] + final state commit (in-place safe).
    ninetoothed::Tensor bs0(s0_p, c_shape, s_c_stride);
    ninetoothed::Tensor bs1(s1_p, c_shape, s_c_stride);
    ninetoothed::Tensor bs2(s2_p, c_shape, s_c_stride);
    ninetoothed::Tensor bx0(ptr_at(qkv_base, (begin + 0) * q_st), c_shape, q_c_stride);
    ninetoothed::Tensor bx1(ptr_at(qkv_base, (begin + 1) * q_st), c_shape, q_c_stride);
    ninetoothed::Tensor bx2(ptr_at(qkv_base, (begin + 2) * q_st), c_shape, q_c_stride);
    ninetoothed::Tensor bt0(ptr_at(qkv_base, (end - 3) * q_st), c_shape, q_c_stride);
    ninetoothed::Tensor bt1(ptr_at(qkv_base, (end - 2) * q_st), c_shape, q_c_stride);
    ninetoothed::Tensor bt2(ptr_at(qkv_base, (end - 1) * q_st), c_shape, q_c_stride);
    ninetoothed::Tensor bw0(w0_p, c_shape, w_c_stride);
    ninetoothed::Tensor bw1(w1_p, c_shape, w_c_stride);
    ninetoothed::Tensor bw2(w2_p, c_shape, w_c_stride);
    ninetoothed::Tensor bw3(w3_p, c_shape, w_c_stride);
    ninetoothed::Tensor bb(bias_ptr, c_shape, b_c_stride);
    ninetoothed::Tensor bo0(ptr_at(out_base, (begin + 0) * o_st), c_shape, o_c_stride);
    ninetoothed::Tensor bo1(ptr_at(out_base, (begin + 1) * o_st), c_shape, o_c_stride);
    ninetoothed::Tensor bo2(ptr_at(out_base, (begin + 2) * o_st), c_shape, o_c_stride);
    ninetoothed::Tensor bns0(ts0_p, c_shape, ts_c_stride);
    ninetoothed::Tensor bns1(ts1_p, c_shape, ts_c_stride);
    ninetoothed::Tensor bns2(ts2_p, c_shape, ts_c_stride);

    int rc_bnd = launch_infini_ops_ninetoothed_causal_conv1d_boundary(
        static_cast<NineToothedStream>(stream_), bs0, bs1, bs2, bx0, bx1, bx2,
        bt0, bt1, bt2, bw0, bw1, bw2, bw3, bb, has_bias_t, bo0, bo1, bo2, bns0,
        bns1, bns2, dtype_index);
    assert(rc_bnd == 0 && "NineToothed CausalConv1d boundary launch failed");
  }

 private:
  static size_t ElemSize(DataType dt) {
    switch (dt) {
      case DataType::kFloat16:
      case DataType::kBFloat16:
        return 2;
      case DataType::kFloat32:
        return 4;
      default:
        return 0;
    }
  }

  static void ReadSmallIndices(const Tensor& t, int64_t* dst, size_t count,
                               typename Runtime<kDev>::Stream stream) {
    if (t.dtype() == DataType::kInt64) {
      Runtime<kDev>::MemcpyAsync(dst, t.data(), count * sizeof(int64_t),
                                 Runtime<kDev>::kMemcpyDeviceToHost, stream);
      Runtime<kDev>::StreamSynchronize(stream);
    } else {
      int32_t tmp[4] = {0, 0, 0, 0};
      Runtime<kDev>::MemcpyAsync(tmp, t.data(), count * sizeof(int32_t),
                                 Runtime<kDev>::kMemcpyDeviceToHost, stream);
      Runtime<kDev>::StreamSynchronize(stream);
      for (size_t i = 0; i < count; ++i) dst[i] = static_cast<int64_t>(tmp[i]);
    }
  }
};

template <>
struct PreferNineToothedDefault<CausalConv1d, Device::Type::kMetax>
    : std::true_type {};

template <>
struct PreferNineToothedDefault<CausalConv1d, Device::Type::kNvidia>
    : std::true_type {};

}  // namespace detail

#if defined(WITH_NVIDIA)
template <>
class Operator<CausalConv1d, Device::Type::kNvidia, 9>
    : public detail::NineToothedCausalConv1dBase<Device::Type::kNvidia> {
 public:
  using detail::NineToothedCausalConv1dBase<
      Device::Type::kNvidia>::NineToothedCausalConv1dBase;
  using detail::NineToothedCausalConv1dBase<Device::Type::kNvidia>::operator();
};
#endif

#if defined(WITH_METAX)
template <>
class Operator<CausalConv1d, Device::Type::kMetax, 9>
    : public detail::NineToothedCausalConv1dBase<Device::Type::kMetax> {
 public:
  using detail::NineToothedCausalConv1dBase<
      Device::Type::kMetax>::NineToothedCausalConv1dBase;
  using detail::NineToothedCausalConv1dBase<Device::Type::kMetax>::operator();
};
#endif

}  // namespace infini::ops

#endif
