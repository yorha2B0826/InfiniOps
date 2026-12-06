#ifndef INFINI_OPS_NINETOOTHED_FUSED_QK_NORM_H_
#define INFINI_OPS_NINETOOTHED_FUSED_QK_NORM_H_

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "base/fused_qk_norm.h"
#include "cuda_runtime_api.h"
#include "data_type.h"
#include "fused_qk_norm/infini_ops_ninetoothed_fused_qk_norm.h"
#include "ninetoothed/tensor.h"

namespace infini::ops {
namespace detail {

static __global__ void PackFusedQkWeights(std::uint16_t* packed_weight,
                                          const std::uint16_t* query_weight,
                                          const std::uint16_t* key_weight,
                                          int64_t num_heads_q,
                                          int64_t num_heads_k,
                                          int64_t head_dim) {
  const auto index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto element_count = (num_heads_q + num_heads_k) * head_dim;
  if (index >= element_count) {
    return;
  }

  const auto head = index / head_dim;
  const auto dimension = index % head_dim;
  packed_weight[index] =
      head < num_heads_q ? query_weight[dimension] : key_weight[dimension];
}

class NineToothedFusedQkNormBase : public FusedQkNorm {
 public:
  using FusedQkNorm::FusedQkNorm;
  using FusedQkNorm::operator();

  NineToothedFusedQkNormBase(Tensor qkv, int64_t num_heads_q,
                            int64_t num_heads_k, int64_t num_heads_v,
                            int64_t head_dim, float eps, Tensor q_weight,
                            Tensor k_weight)
      : FusedQkNorm(qkv, num_heads_q, num_heads_k, num_heads_v, head_dim, eps,
                    q_weight, k_weight),
        device_index_{qkv.device().index()} {}

  ~NineToothedFusedQkNormBase() override {
    if (packed_weights_.empty() || cudaSetDevice(device_index_) != cudaSuccess)
      return;
    for (const auto& entry : packed_weights_) cudaFree(entry.second);
  }

  static bool supports(Tensor qkv, int64_t num_heads_q, int64_t num_heads_k,
                       int64_t num_heads_v, int64_t head_dim, float,
                       Tensor q_weight, Tensor k_weight) {
    if (qkv.ndim() != 2 || !qkv.IsContiguous() || head_dim != 128 ||
        qkv.size(1) % head_dim != 0 || num_heads_q <= 0 || num_heads_k <= 0 ||
        num_heads_v < 0)
      return false;
    const auto q_heads = static_cast<std::uint64_t>(num_heads_q);
    const auto k_heads = static_cast<std::uint64_t>(num_heads_k);
    const auto v_heads = static_cast<std::uint64_t>(num_heads_v);
    const auto packed_heads = qkv.size(1) / head_dim;
    if (q_heads > packed_heads || k_heads > packed_heads - q_heads ||
        v_heads != packed_heads - q_heads - k_heads)
      return false;
    return qkv.dtype() == DataType::kBFloat16 && q_weight.ndim() == 1 &&
           q_weight.size(0) == head_dim && q_weight.stride(0) == 1 &&
           k_weight.ndim() == 1 && k_weight.size(0) == head_dim &&
           k_weight.stride(0) == 1 && q_weight.dtype() == qkv.dtype() &&
           k_weight.dtype() == qkv.dtype() && q_weight.device() == qkv.device() &&
           k_weight.device() == qkv.device();
  }

  void operator()(Tensor qkv, int64_t num_heads_q, int64_t num_heads_k,
                  int64_t num_heads_v, int64_t head_dim, float eps,
                  Tensor q_weight, Tensor k_weight) const override {
    if (qkv.size(0) == 0) return;

    const auto qk_heads = static_cast<std::uint64_t>(num_heads_q + num_heads_k);
    const auto total_heads =
        static_cast<std::uint64_t>(num_heads_q + num_heads_k + num_heads_v);

    std::vector<std::uint64_t> qkv_sizes{
        static_cast<std::uint64_t>(qkv.size(0)), qk_heads,
        static_cast<std::uint64_t>(head_dim)};
    std::vector<std::int64_t> qkv_strides{
        static_cast<std::int64_t>(total_heads * head_dim), head_dim, 1};
    std::vector<std::uint64_t> weight_sizes{
        static_cast<std::uint64_t>(qkv.size(0)), qk_heads,
        static_cast<std::uint64_t>(head_dim)};
    std::vector<std::int64_t> weight_strides{
        0, static_cast<std::int64_t>(head_dim), 1};
    std::uint64_t scalar_shape[1] = {};
    std::int64_t scalar_strides[1] = {};
    double eps_value = static_cast<double>(eps);
    std::int64_t width_value = static_cast<std::int64_t>(head_dim);

    const auto packed_weight_elements =
        static_cast<std::size_t>(qk_heads * head_dim);
    void* packed_weight =
        PackedWeightForStream(packed_weight_elements * sizeof(std::uint16_t));
    const auto block_size = 128;
    const auto block_count =
        (packed_weight_elements + block_size - 1) / block_size;
    PackFusedQkWeights<<<static_cast<unsigned int>(block_count), block_size, 0,
                         static_cast<cudaStream_t>(stream_)>>>(
        static_cast<std::uint16_t*>(packed_weight),
        static_cast<const std::uint16_t*>(q_weight.data()),
        static_cast<const std::uint16_t*>(k_weight.data()), num_heads_q,
        num_heads_k, head_dim);
    CheckRuntime(cudaGetLastError(), "weight packing launch");

    ninetoothed::Tensor qkv_input(const_cast<void*>(qkv.data()),
                                  qkv_sizes.data(), qkv_strides.data());
    ninetoothed::Tensor qkv_output(const_cast<void*>(qkv.data()),
                                   qkv_sizes.data(), qkv_strides.data());
    ninetoothed::Tensor weight_tensor(packed_weight, weight_sizes.data(),
                                      weight_strides.data());
    ninetoothed::Tensor eps_tensor(eps_value, scalar_shape, scalar_strides);
    ninetoothed::Tensor width_tensor(width_value, scalar_shape, scalar_strides);

    const auto result = launch_infini_ops_ninetoothed_fused_qk_norm(
        static_cast<NineToothedStream>(stream_), qkv_input, weight_tensor,
        eps_tensor, qkv_output, width_tensor);
    if (result != 0)
      throw std::runtime_error("NineToothed FusedQkNorm launch failed: " +
                               std::to_string(result));
  }

 private:
  static void CheckRuntime(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("NineToothed FusedQkNorm ") +
                               operation + " failed: " +
                               std::to_string(static_cast<int>(status)));
  }

  void* PackedWeightForStream(std::size_t bytes) const {
    auto entry = packed_weights_.find(stream_);
    if (entry != packed_weights_.end()) return entry->second;

    // A cached operator can enqueue work on different streams from the
    // same host thread. The asynchronous packing writes must stay separate.
    CheckRuntime(cudaSetDevice(device_index_), "device selection");
    auto inserted = packed_weights_.try_emplace(stream_, nullptr).first;
    const auto status = cudaMalloc(&inserted->second, bytes);
    if (status != cudaSuccess) {
      packed_weights_.erase(inserted);
      CheckRuntime(status, "weight allocation");
    }
    return inserted->second;
  }

  mutable std::unordered_map<void*, void*> packed_weights_;

  int device_index_;
};

}  // namespace detail

template <>
class Operator<FusedQkNorm, Device::Type::kNvidia, 9>
    : public detail::NineToothedFusedQkNormBase {
 public:
  using detail::NineToothedFusedQkNormBase::NineToothedFusedQkNormBase;
  using detail::NineToothedFusedQkNormBase::operator();
};

template <>
class Operator<FusedQkNorm, Device::Type::kMetax, 9>
    : public detail::NineToothedFusedQkNormBase {
 public:
  using detail::NineToothedFusedQkNormBase::NineToothedFusedQkNormBase;
  using detail::NineToothedFusedQkNormBase::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_FUSED_QK_NORM_H_
