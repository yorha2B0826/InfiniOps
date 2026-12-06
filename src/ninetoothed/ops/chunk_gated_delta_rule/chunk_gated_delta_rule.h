#ifndef INFINI_OPS_NINETOOTHED_CHUNK_GATED_DELTA_RULE_H_
#define INFINI_OPS_NINETOOTHED_CHUNK_GATED_DELTA_RULE_H_

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <optional>
#include <stdexcept>

#include "base/chunk_gated_delta_rule.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_compute_p.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_compute_u.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_compute_w.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_cumsum.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_exp_2d.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_inv16.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_l2norm.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_merge16.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_output_pass.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_pad_2d.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_scale_k_t.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_scale_q.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_state_in.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_state_out.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_cgdr_state_pass.h"
#include "data_type.h"
#include "ninetoothed/tensor.h"
#include "runtime.h"

namespace infini::ops {

namespace detail {

template <Device::Type kDev>
class NineToothedChunkGatedDeltaRuleBase : public ChunkGatedDeltaRule {
 public:
  using ChunkGatedDeltaRule::ChunkGatedDeltaRule;
  using ChunkGatedDeltaRule::operator();

  static constexpr size_t kChunk = 32;
  static constexpr size_t kHalf = 16;
  static constexpr size_t kDim = 128;

  static bool supports(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor g, const Tensor beta,
                       const Tensor /*initial_state*/,
                       const std::optional<Tensor> cu_seqlens,
                       const std::optional<Tensor> /*initial_state_indices*/,
                       const std::optional<Tensor> /*final_state_indices*/,
                       const Tensor /*out*/,
                       const std::optional<Tensor> /*final_state*/,
                       bool /*use_qk_l2norm*/, size_t /*chunk_size*/) {
    if (ninetoothed::DataTypeIndex(q.dtype()) < 0) return false;
    if (g.dtype() != DataType::kFloat32 || beta.dtype() != DataType::kFloat32) {
      return false;
    }
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) return false;
    if (q.size(3) != kDim || v.size(3) != kDim) return false;
    const size_t B = cu_seqlens ? cu_seqlens->numel() - 1 : q.size(0);
    return B == 1 && q.size(1) >= 1;
  }

  std::size_t workspace_size_in_bytes() const override {
    if (B_ == 0 || T_ == 0) return 0;
    const size_t elem_size = ElemSize(data_type_);
    const size_t num_chunks = (T_ + kChunk - 1) / kChunk;
    const size_t T_pad = num_chunks * kChunk;
    size_t offset = 0;
    auto alloc_bytes = [&](size_t bytes) {
      offset = Align256(offset + bytes);
    };
    // FP32 buffers
    alloc_bytes(Hv_ * T_pad * sizeof(float));        // g_cum
    alloc_bytes(Hv_ * T_pad * sizeof(float));        // beta_pad
    alloc_bytes(Hv_ * num_chunks * sizeof(float));   // exp_gl
    alloc_bytes(Hv_ * kDim * kDim * sizeof(float));  // init_h
    alloc_bytes(Hv_ * kDim * kDim * sizeof(float));  // final_h
    // data_type_ buffers (BF16/FP16/FP32)
    alloc_bytes(Hk_ * T_pad * kDim * elem_size);                    // q_n (Hk only!)
    alloc_bytes(Hk_ * T_pad * kDim * elem_size);                    // k_n (Hk only!)
    alloc_bytes(Hv_ * num_chunks * kChunk * kChunk * elem_size);    // m_buf
    alloc_bytes(Hv_ * num_chunks * kChunk * kChunk * elem_size);    // p_buf
    alloc_bytes(Hv_ * T_pad * kDim * elem_size);                    // w_out
    alloc_bytes(Hv_ * T_pad * kDim * elem_size);                    // u_out
    alloc_bytes(Hv_ * T_pad * kDim * elem_size);                    // q_g
    alloc_bytes(Hv_ * num_chunks * kDim * kChunk * elem_size);      // k_dec_t
    alloc_bytes(Hv_ * num_chunks * kDim * kDim * elem_size);        // h_hist
    return offset;
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_state, bool use_qk_l2norm,
                  size_t chunk_size) const override {
    CheckInvocation({q, k, v, g, beta, initial_state, cu_seqlens,
                     initial_state_indices, final_state_indices, out,
                     final_state},
                    use_qk_l2norm, chunk_size);
    if (B_ == 0 || T_ == 0) return;

    const int dtype_index = ninetoothed::DataTypeIndex(data_type_);
    assert(dtype_index >= 0);
    const size_t elem_size = ElemSize(data_type_);
    auto stream = static_cast<typename Runtime<kDev>::Stream>(stream_);

    int64_t begin = 0;
    int64_t end = static_cast<int64_t>(T_);
    if (cu_seqlens) {
      int64_t bounds[2] = {0, 0};
      ReadSmallIndices(*cu_seqlens, bounds, 2, stream);
      begin = bounds[0];
      end = bounds[1];
      if (begin < 0 || end < begin || end > static_cast<int64_t>(T_)) return;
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

    const size_t length = static_cast<size_t>(end - begin);
    const Tensor& target_state =
        final_state_indices ? initial_state : *final_state;
    const int64_t target_slot = final_state_indices ? write_slot : 0;

    auto ptr_at = [](const void* base, int64_t elem_offset,
                     size_t esize) -> void* {
      return static_cast<void*>(
          const_cast<char*>(static_cast<const char*>(base)) +
          elem_offset * static_cast<int64_t>(esize));
    };

    void* init_state_ptr =
        ptr_at(initial_state.data(), read_slot * initial_state.stride(0),
               elem_size);
    void* final_state_ptr =
        ptr_at(target_state.data(), target_slot * target_state.stride(0),
               elem_size);

    if (length == 0) {
      if (init_state_ptr != final_state_ptr) {
        Runtime<kDev>::MemcpyAsync(
            final_state_ptr, init_state_ptr, Hv_ * kDim * kDim * elem_size,
            Runtime<kDev>::kMemcpyDeviceToDevice, stream);
      }
      return;
    }

    const size_t num_chunks = (length + kChunk - 1) / kChunk;
    const size_t T_pad = num_chunks * kChunk;
    assert(workspace_ != nullptr &&
           workspace_size_in_bytes_ >= workspace_size_in_bytes());

    auto* ws = static_cast<char*>(workspace_);
    size_t ws_off = 0;
    auto next_buf = [&](size_t bytes) -> void* {
      void* p = static_cast<void*>(ws + ws_off);
      ws_off = Align256(ws_off + bytes);
      return p;
    };

    void* g_cum_p = next_buf(Hv_ * T_pad * sizeof(float));
    void* beta_pad_p = next_buf(Hv_ * T_pad * sizeof(float));
    void* exp_gl_p = next_buf(Hv_ * num_chunks * sizeof(float));
    void* init_h_p = next_buf(Hv_ * kDim * kDim * sizeof(float));
    void* final_h_p = next_buf(Hv_ * kDim * kDim * sizeof(float));

    void* q_n_p = next_buf(Hk_ * T_pad * kDim * elem_size);
    void* k_n_p = next_buf(Hk_ * T_pad * kDim * elem_size);
    const size_t m_bytes = Hv_ * num_chunks * kChunk * kChunk * elem_size;
    void* m_buf_p = next_buf(m_bytes);
    void* p_buf_p = next_buf(m_bytes);
    void* w_out_p = next_buf(Hv_ * T_pad * kDim * elem_size);
    void* u_out_p = next_buf(Hv_ * T_pad * kDim * elem_size);
    void* q_g_p = next_buf(Hv_ * T_pad * kDim * elem_size);
    void* k_dec_t_p = next_buf(Hv_ * num_chunks * kDim * kChunk * elem_size);
    void* h_hist_p = next_buf(Hv_ * num_chunks * kDim * kDim * elem_size);

    auto nt_stream = static_cast<NineToothedStream>(stream_);
    EnsureDriverContext();
    std::uint64_t empty_sh[1] = {};
    std::int64_t empty_st[1] = {};

    const uint64_t Hv64 = static_cast<uint64_t>(Hv_);
    const uint64_t Hk64 = static_cast<uint64_t>(Hk_);
    const uint64_t grp64 = static_cast<uint64_t>(Hv_ / Hk_);
    const uint64_t len64 = static_cast<uint64_t>(length);
    const uint64_t tpad64 = static_cast<uint64_t>(T_pad);
    const uint64_t nc64 = static_cast<uint64_t>(num_chunks);
    const uint64_t C64 = static_cast<uint64_t>(kChunk);
    const uint64_t H64 = static_cast<uint64_t>(kHalf);
    const uint64_t D64 = static_cast<uint64_t>(kDim);

    // 1. Chunk-local cumsum g -> g_cum [Hv, T_pad], and zero-pad beta -> beta_pad [Hv, T_pad]
    std::uint64_t gb_in_sh[2] = {Hv64, len64};
    std::int64_t g_in_st[2] = {g.stride(2), g.stride(1)};
    std::int64_t b_in_st[2] = {beta.stride(2), beta.stride(1)};
    std::uint64_t gb_pad_sh[2] = {Hv64, tpad64};
    std::int64_t gb_pad_st[2] = {static_cast<int64_t>(T_pad), 1};
    void* g_in_p = ptr_at(g.data(), begin * g.stride(1), sizeof(float));
    void* b_in_p = ptr_at(beta.data(), begin * beta.stride(1), sizeof(float));
    ninetoothed::Tensor t_g_in(g_in_p, gb_in_sh, g_in_st);
    ninetoothed::Tensor t_g_cum(g_cum_p, gb_pad_sh, gb_pad_st);
    ninetoothed::Tensor t_b_in(b_in_p, gb_in_sh, b_in_st);
    ninetoothed::Tensor t_b_pad(beta_pad_p, gb_pad_sh, gb_pad_st);
    int rc = launch_infini_ops_ninetoothed_cgdr_cumsum(nt_stream, t_g_in, t_g_cum, 32);
    assert(rc == 0);
    rc = launch_infini_ops_ninetoothed_cgdr_pad_2d(nt_stream, t_b_in, t_b_pad, 32);
    assert(rc == 0);

    // 2. Tiled L2-norm on [Hk, length, D] -> [Hk, T_pad, D] (no GQA duplication, zero-padded tail)
    std::uint64_t qk_in_sh[3] = {Hk64, len64, D64};
    std::int64_t q_in_st[3] = {q.stride(2), q.stride(1), q.stride(3)};
    std::int64_t k_in_st[3] = {k.stride(2), k.stride(1), k.stride(3)};
    std::uint64_t qk_pad_sh[3] = {Hk64, tpad64, D64};
    std::int64_t qk_pad_st[3] = {static_cast<int64_t>(T_pad * kDim), static_cast<int64_t>(kDim), 1};
    void* q_in_p = ptr_at(q.data(), begin * q.stride(1), elem_size);
    void* k_in_p = ptr_at(k.data(), begin * k.stride(1), elem_size);
    double q_scale = 1.0 / std::sqrt(static_cast<double>(kDim));
    double k_scale = 1.0;
    int32_t l2_flag = use_qk_l2norm ? 1 : 0;

    ninetoothed::Tensor t_q_in(q_in_p, qk_in_sh, q_in_st);
    ninetoothed::Tensor t_k_in(k_in_p, qk_in_sh, k_in_st);
    ninetoothed::Tensor t_qn3(q_n_p, qk_pad_sh, qk_pad_st);
    ninetoothed::Tensor t_kn3(k_n_p, qk_pad_sh, qk_pad_st);
    ninetoothed::Tensor t_q_sc(q_scale, empty_sh, empty_st);
    ninetoothed::Tensor t_k_sc(k_scale, empty_sh, empty_st);
    ninetoothed::Tensor t_l2(l2_flag, empty_sh, empty_st);

    rc = launch_infini_ops_ninetoothed_cgdr_l2norm(
        nt_stream, t_q_in, t_q_sc, t_l2, t_qn3, dtype_index, 32, 128);
    assert(rc == 0);
    rc = launch_infini_ops_ninetoothed_cgdr_l2norm(
        nt_stream, t_k_in, t_k_sc, t_l2, t_kn3, dtype_index, 32, 128);
    assert(rc == 0);

    // 3. Block-triangular WY inversion M = (I + A)^(-1) using exact 16x16 diag inv + 16x16 merge
    Runtime<kDev>::MemsetAsync(m_buf_p, 0, m_bytes, stream);

    std::uint64_t kh_sh[5] = {Hk64, grp64, nc64, H64, D64};
    std::int64_t kh_st[5] = {
        static_cast<int64_t>(T_pad * kDim), 0,
        static_cast<int64_t>(kChunk * kDim), static_cast<int64_t>(kDim), 1};
    std::uint64_t gh_sh[4] = {Hk64, grp64, nc64, H64};
    std::int64_t gh_st[4] = {
        static_cast<int64_t>(grp64 * T_pad), static_cast<int64_t>(T_pad),
        static_cast<int64_t>(kChunk), 1};
    std::uint64_t mh_sh[5] = {Hk64, grp64, nc64, H64, H64};
    std::int64_t mh_st[5] = {
        static_cast<int64_t>(grp64 * nc64 * C64 * C64),
        static_cast<int64_t>(nc64 * C64 * C64),
        static_cast<int64_t>(C64 * C64),
        static_cast<int64_t>(C64), 1};

    void* k0_p = k_n_p;
    void* k1_p = ptr_at(k_n_p, static_cast<int64_t>(kHalf * kDim), elem_size);
    void* g0_p = g_cum_p;
    void* g1_p = ptr_at(g_cum_p, static_cast<int64_t>(kHalf), sizeof(float));
    void* b0_p = beta_pad_p;
    void* b1_p = ptr_at(beta_pad_p, static_cast<int64_t>(kHalf), sizeof(float));
    void* l00_p = m_buf_p;
    void* l11_p = ptr_at(m_buf_p, static_cast<int64_t>(kHalf * kChunk + kHalf), elem_size);
    void* m10_p = ptr_at(m_buf_p, static_cast<int64_t>(kHalf * kChunk), elem_size);

    ninetoothed::Tensor t_k0(k0_p, kh_sh, kh_st);
    ninetoothed::Tensor t_k1(k1_p, kh_sh, kh_st);
    ninetoothed::Tensor t_g0(g0_p, gh_sh, gh_st);
    ninetoothed::Tensor t_g1(g1_p, gh_sh, gh_st);
    ninetoothed::Tensor t_b0(b0_p, gh_sh, gh_st);
    ninetoothed::Tensor t_b1(b1_p, gh_sh, gh_st);
    ninetoothed::Tensor t_l00(l00_p, mh_sh, mh_st);
    ninetoothed::Tensor t_l11(l11_p, mh_sh, mh_st);
    ninetoothed::Tensor t_m10(m10_p, mh_sh, mh_st);

    rc = launch_infini_ops_ninetoothed_cgdr_inv16(
        nt_stream, t_k0, t_g0, t_b0, t_l00, dtype_index, 16, 128);
    assert(rc == 0);
    rc = launch_infini_ops_ninetoothed_cgdr_inv16(
        nt_stream, t_k1, t_g1, t_b1, t_l11, dtype_index, 16, 128);
    assert(rc == 0);
    rc = launch_infini_ops_ninetoothed_cgdr_merge16(
        nt_stream, t_k0, t_k1, t_g0, t_g1, t_b1, t_l00, t_l11, t_m10, dtype_index, 16, 128);
    assert(rc == 0);

    // 4. Compute WY factors W, U, and intra-chunk P (zero-copy GQA views on q_n, k_n)
    std::uint64_t qk4_sh[4] = {Hk64, grp64, tpad64, D64};
    std::int64_t qk4_gqa_st[4] = {
        static_cast<int64_t>(T_pad * kDim), 0, static_cast<int64_t>(kDim), 1};
    std::int64_t hv4_st[4] = {
        static_cast<int64_t>(grp64 * T_pad * kDim),
        static_cast<int64_t>(T_pad * kDim),
        static_cast<int64_t>(kDim), 1};
    std::uint64_t gb3_sh[3] = {Hk64, grp64, tpad64};
    std::int64_t gb3_st[3] = {
        static_cast<int64_t>(grp64 * T_pad), static_cast<int64_t>(T_pad), 1};
    std::uint64_t mp5_sh[5] = {Hk64, grp64, nc64, C64, C64};
    std::int64_t mp5_st[5] = {
        static_cast<int64_t>(grp64 * nc64 * C64 * C64),
        static_cast<int64_t>(nc64 * C64 * C64),
        static_cast<int64_t>(C64 * C64),
        static_cast<int64_t>(C64), 1};
    std::uint64_t mp4_sh[4] = {Hv64, nc64, C64, C64};
    std::int64_t mp4_st[4] = {
        static_cast<int64_t>(nc64 * C64 * C64),
        static_cast<int64_t>(C64 * C64),
        static_cast<int64_t>(C64), 1};
    std::uint64_t seq3_len_sh[3] = {Hv64, len64, D64};
    std::uint64_t seq3_pad_sh[3] = {Hv64, tpad64, D64};
    std::int64_t seq3_pad_st[3] = {
        static_cast<int64_t>(T_pad * kDim), static_cast<int64_t>(kDim), 1};

    ninetoothed::Tensor t_qn4(q_n_p, qk4_sh, qk4_gqa_st);
    ninetoothed::Tensor t_kn4(k_n_p, qk4_sh, qk4_gqa_st);
    ninetoothed::Tensor t_g3(g_cum_p, gb3_sh, gb3_st);
    ninetoothed::Tensor t_b3(beta_pad_p, gb3_sh, gb3_st);
    ninetoothed::Tensor t_m5(m_buf_p, mp5_sh, mp5_st);
    ninetoothed::Tensor t_p5(p_buf_p, mp5_sh, mp5_st);
    ninetoothed::Tensor t_m4(m_buf_p, mp4_sh, mp4_st);
    ninetoothed::Tensor t_p4(p_buf_p, mp4_sh, mp4_st);
    ninetoothed::Tensor t_w4(w_out_p, qk4_sh, hv4_st);
    ninetoothed::Tensor t_w3(w_out_p, seq3_pad_sh, seq3_pad_st);
    ninetoothed::Tensor t_u3(u_out_p, seq3_pad_sh, seq3_pad_st);

    void* v_in_p = ptr_at(v.data(), begin * v.stride(1), elem_size);
    std::int64_t v_in_st[3] = {v.stride(2), v.stride(1), v.stride(3)};
    ninetoothed::Tensor t_v_in(v_in_p, seq3_len_sh, v_in_st);

    rc = launch_infini_ops_ninetoothed_cgdr_compute_w(
        nt_stream, t_m5, t_kn4, t_g3, t_b3, t_w4, dtype_index, 32, 128);
    assert(rc == 0);
    rc = launch_infini_ops_ninetoothed_cgdr_compute_u(
        nt_stream, t_m4, t_v_in, t_b_pad, t_u3, dtype_index, 32, 128);
    assert(rc == 0);
    rc = launch_infini_ops_ninetoothed_cgdr_compute_p(
        nt_stream, t_qn4, t_kn4, t_g3, t_p5, dtype_index, 32, 128);
    assert(rc == 0);

    // 5. Scale Q_g, K_dec_t, exp_gl, and load init_h
    ninetoothed::Tensor t_qg4(q_g_p, qk4_sh, hv4_st);
    ninetoothed::Tensor t_qg3(q_g_p, seq3_pad_sh, seq3_pad_st);
    rc = launch_infini_ops_ninetoothed_cgdr_scale_q(
        nt_stream, t_qn4, t_g3, t_qg4, dtype_index, 32, 128);
    assert(rc == 0);

    void* g_last_p = ptr_at(g_cum_p, static_cast<int64_t>(kChunk - 1), sizeof(float));
    std::uint64_t gl3_sh[3] = {Hk64, grp64, nc64};
    std::int64_t gl3_st[3] = {
        static_cast<int64_t>(grp64 * T_pad), static_cast<int64_t>(T_pad),
        static_cast<int64_t>(kChunk)};
    std::uint64_t gl2_sh[2] = {Hv64, nc64};
    std::int64_t gl2_st[2] = {static_cast<int64_t>(T_pad), static_cast<int64_t>(kChunk)};
    std::int64_t egl2_st[2] = {static_cast<int64_t>(nc64), 1};
    ninetoothed::Tensor t_gl3(g_last_p, gl3_sh, gl3_st);
    ninetoothed::Tensor t_gl2(g_last_p, gl2_sh, gl2_st);
    ninetoothed::Tensor t_egl2(exp_gl_p, gl2_sh, egl2_st);

    std::uint64_t kt5_sh[5] = {Hk64, grp64, nc64, D64, C64};
    std::int64_t kt5_st[5] = {
        static_cast<int64_t>(grp64 * nc64 * D64 * C64),
        static_cast<int64_t>(nc64 * D64 * C64),
        static_cast<int64_t>(D64 * C64),
        static_cast<int64_t>(C64), 1};
    std::uint64_t kt4_sh[4] = {Hv64, nc64, D64, C64};
    std::int64_t kt4_st[4] = {
        static_cast<int64_t>(nc64 * D64 * C64),
        static_cast<int64_t>(D64 * C64),
        static_cast<int64_t>(C64), 1};
    ninetoothed::Tensor t_kt5(k_dec_t_p, kt5_sh, kt5_st);
    ninetoothed::Tensor t_kt4(k_dec_t_p, kt4_sh, kt4_st);

    rc = launch_infini_ops_ninetoothed_cgdr_scale_k_t(
        nt_stream, t_kn4, t_g3, t_gl3, t_kt5, dtype_index, 32, 128);
    assert(rc == 0);
    rc = launch_infini_ops_ninetoothed_cgdr_exp_2d(nt_stream, t_gl2, t_egl2);
    assert(rc == 0);

    std::uint64_t st_sh[3] = {Hv64, D64, D64};
    std::int64_t st_in_st[3] = {
        initial_state.stride(1), initial_state.stride(2), initial_state.stride(3)};
    std::int64_t st_out_st[3] = {
        target_state.stride(1), target_state.stride(2), target_state.stride(3)};
    std::int64_t h_st[3] = {
        static_cast<int64_t>(D64 * D64), static_cast<int64_t>(D64), 1};
    ninetoothed::Tensor t_s_in(init_state_ptr, st_sh, st_in_st);
    ninetoothed::Tensor t_init_h(init_h_p, st_sh, h_st);
    ninetoothed::Tensor t_final_h(final_h_p, st_sh, h_st);
    ninetoothed::Tensor t_s_out(final_state_ptr, st_sh, st_out_st);

    rc = launch_infini_ops_ninetoothed_cgdr_state_in(
        nt_stream, t_s_in, t_init_h, dtype_index);
    assert(rc == 0);

    // 6. FLA Stage A: Sequential state recurrence (H resident in FP32 regs, Tensor Core dot)
    std::uint64_t hh_sh[4] = {Hv64, nc64, D64, D64};
    std::int64_t hh_st[4] = {
        static_cast<int64_t>(nc64 * D64 * D64),
        static_cast<int64_t>(D64 * D64),
        static_cast<int64_t>(D64), 1};
    ninetoothed::Tensor t_hh(h_hist_p, hh_sh, hh_st);

    rc = launch_infini_ops_ninetoothed_cgdr_state_pass(
        nt_stream, t_kt4, t_w3, t_u3, t_egl2, t_init_h, t_hh, t_final_h,
        dtype_index, 32, 128, 32);
    assert(rc == 0);

    // 7. FLA Stage B: Parallel output pass directly into out [Hv, length, D] + final_state writeback
    void* out_p = ptr_at(out.data(), begin * out.stride(1), elem_size);
    std::int64_t out_st[3] = {out.stride(2), out.stride(1), out.stride(3)};
    ninetoothed::Tensor t_out(out_p, seq3_len_sh, out_st);

    rc = launch_infini_ops_ninetoothed_cgdr_output_pass(
        nt_stream, t_qg3, t_w3, t_u3, t_p4, t_hh, t_out, dtype_index, 32, 128, 32);
    assert(rc == 0);

    rc = launch_infini_ops_ninetoothed_cgdr_state_out(
        nt_stream, t_final_h, t_s_out, dtype_index);
    assert(rc == 0);
  }

 private:
  static void EnsureDriverContext() {
    CUcontext ctx = nullptr;
    CUresult res = cuCtxGetCurrent(&ctx);
    if (res != CUDA_SUCCESS || ctx == nullptr) {
      cudaFree(nullptr);
    }
  }

  static constexpr size_t Align256(size_t n) { return (n + 255) & ~size_t{255}; }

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
struct PreferNineToothedDefault<ChunkGatedDeltaRule, Device::Type::kMetax>
    : std::true_type {};

template <>
struct PreferNineToothedDefault<ChunkGatedDeltaRule, Device::Type::kNvidia>
    : std::true_type {};

}  // namespace detail

#if defined(WITH_NVIDIA)
template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kNvidia, 9>
    : public detail::NineToothedChunkGatedDeltaRuleBase<Device::Type::kNvidia> {
 public:
  using detail::NineToothedChunkGatedDeltaRuleBase<
      Device::Type::kNvidia>::NineToothedChunkGatedDeltaRuleBase;
  using detail::NineToothedChunkGatedDeltaRuleBase<
      Device::Type::kNvidia>::operator();
};
#endif

#if defined(WITH_METAX)
template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kMetax, 9>
    : public detail::NineToothedChunkGatedDeltaRuleBase<Device::Type::kMetax> {
 public:
  using detail::NineToothedChunkGatedDeltaRuleBase<
      Device::Type::kMetax>::NineToothedChunkGatedDeltaRuleBase;
  using detail::NineToothedChunkGatedDeltaRuleBase<
      Device::Type::kMetax>::operator();
};
#endif

}  // namespace infini::ops

#endif
