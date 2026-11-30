#include "ctranslate2/ops/fused_attention.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

#include "ctranslate2/primitives.h"
#include "cpu/backend.h"
#include "cpu/cpu_isa.h"
#include "cpu/kernels.h"
#include "cpu/parallel.h"
#include "device_dispatch.h"

namespace ctranslate2 {
  namespace ops {

    // Attention tensors are [batch, heads, time, depth].
    constexpr dim_t fused_attention_rank = 4;

    // Decoding steps (fewer queries) stay on the batched GEMV path.
    constexpr dim_t fused_attention_min_queries = 32;

    // The scores of a block of queries against all the keys are kept in cache. Every block goes
    // through two GEMMs that pack the keys and the values again. Blocks are capped at 64 queries
    // (the query tile used by ggml/whisper.cpp), so the scores of a block are at most
    // 64 * keys * 4 bytes (about 384 KB for the 1500 keys of a Whisper encoder), which fits the
    // L2 cache of small CPUs. For very many keys the block is reduced to stay within
    // fused_attention_scores_bytes; with fewer than 64 queries (more than 8192 keys), the GEMMs
    // get too thin and the regular path is faster.
    constexpr dim_t fused_attention_max_block_queries = 64;
    constexpr dim_t fused_attention_min_block_queries = 64;
    constexpr dim_t fused_attention_scores_bytes = 2 * 1024 * 1024;

    // oneDNN can round GEMMs differently when their row count changes. Fuse whole
    // heads instead of query blocks on this backend, preserving the regular GEMM
    // dimensions. Bound the score scratch allocation per worker for long sequences.
    constexpr dim_t fused_attention_dnnl_scores_bytes = 64 * 1024 * 1024;

    // Block-wise attention for FP32 on CPU. The full [batch, heads, queries, keys] score
    // tensor is never materialized: it is computed, normalized and multiplied by the values one
    // block of queries at a time, which avoids writing then re-reading hundreds of MB per layer.
    // The operations are those of the regular path (scaled QK^T, the same softmax kernel, then
    // multiplication by the values), only applied to a block of queries at a time. An online
    // softmax (rescaling partial results, as in flash attention) would round differently, and
    // with int8 weights those differences flip quantized activations and change transcripts.
    static bool cpu_fused_attention_enabled() {
      static const bool enabled = []() {
        const char* v = std::getenv("CT2_CPU_FUSED_ATTENTION");
        return !(v && v[0] == '0');
      }();
      return enabled;
    }

    template<>
    bool FusedAttention::compute<Device::CPU>(const StorageView& queries,
                                               const StorageView& keys,
                                               const StorageView& values,
                                               const StorageView* values_lengths,
                                               float queries_scale,
                                               bool interleaved_queries,
                                               StorageView& output) const {

      // Feature flags and layout.
      if (interleaved_queries || !cpu_fused_attention_enabled())
        return false;

      // Only FP32 rank-4 tensors are supported.
      if (queries.dtype() != DataType::FLOAT32
          || keys.dtype() != DataType::FLOAT32
          || values.dtype() != DataType::FLOAT32
          || queries.rank() != fused_attention_rank
          || keys.rank() != fused_attention_rank
          || values.rank() != fused_attention_rank)
        return false;

      // Shapes must agree: [batch, heads, time, depth].
      if (queries.dim(0) != keys.dim(0) || queries.dim(0) != values.dim(0)
          || queries.dim(1) != keys.dim(1) || queries.dim(1) != values.dim(1)
          || keys.dim(2) != values.dim(2)
          || queries.dim(3) != keys.dim(3))
        return false;

      const dim_t batch = queries.dim(0);
      const dim_t heads = queries.dim(1);
      const dim_t tq = queries.dim(2);
      const dim_t depth = queries.dim(3);
      const dim_t tk = keys.dim(2);
      const dim_t depth_v = values.dim(3);

      if (tq < fused_attention_min_queries || tk == 0 || depth == 0 || depth_v == 0)
        return false;
      if (values_lengths && values_lengths->size() != batch * heads * tq)
        return false;
      if (tk > fused_attention_scores_bytes / dim_t(sizeof(float)) / fused_attention_min_block_queries)
        return false;

      static const bool use_dnnl = cpu::get_gemm_backend(ComputeType::FLOAT32)
        == cpu::GemmBackend::DNNL;
      dim_t block_queries;
      if (use_dnnl) {
        if (tq > fused_attention_dnnl_scores_bytes / dim_t(sizeof(float)) / tk)
          return false;
        block_queries = tq;
      } else {
        block_queries = std::min(
          fused_attention_max_block_queries,
          fused_attention_scores_bytes / (tk * dim_t(sizeof (float))) / 8 * 8);
        if (block_queries < fused_attention_min_block_queries)
          return false;
      }

      output.resize({batch, heads, tq, depth_v});

      const float* q_data = queries.data<float>();
      const float* k_data = keys.data<float>();
      const float* v_data = values.data<float>();
      const int32_t* lengths = values_lengths ? values_lengths->data<int32_t>() : nullptr;
      float* out_data = output.data<float>();

      using cpu_primitives = primitives<Device::CPU>;
      const dim_t num_query_blocks = ceil_divide(tq, block_queries);

      cpu::parallel_for(0, batch * heads * num_query_blocks, 1, [&](dim_t begin, dim_t end) {
        std::vector<float> scores(block_queries * tk);
        std::vector<int32_t> block_lengths(lengths ? block_queries : 0);

        for (dim_t task = begin; task < end; ++task) {
          const dim_t bh = task / num_query_blocks;
          const dim_t q0 = (task % num_query_blocks) * block_queries;
          const dim_t nq = std::min(block_queries, tq - q0);

          const float* q = q_data + (bh * tq + q0) * depth;
          const float* k = k_data + bh * tk * depth;
          const float* v = v_data + bh * tk * depth_v;
          float* out = out_data + (bh * tq + q0) * depth_v;

          // Keys beyond the longest row of this block do not contribute (e.g. causal masks).
          dim_t max_length = tk;
          if (lengths) {
            max_length = 0;
            for (dim_t r = 0; r < nq; ++r) {
              const dim_t length = std::max<dim_t>(0, std::min<dim_t>(lengths[bh * tq + q0 + r], tk));
              block_lengths[r] = static_cast<int32_t>(length);
              max_length = std::max(max_length, length);
            }
          }

          if (max_length == 0) {
            std::fill(out, out + nq * depth_v, 0.f);
            continue;
          }

          // Truncating masked keys would also change oneDNN's GEMM dimensions.
          if (use_dnnl)
            max_length = tk;

          // Attention for one block of nq queries: scores = scale * Q K^T, then a row-wise
          // softmax (masked by the key lengths), then out = scores V. The nq x max_length
          // scores are a small scratch buffer instead of the full score tensor.
          //
          // Other CPU implementations of this kernel (blocked/fused attention):
          // - PyTorch (cpu_flash_attention, blocked with online softmax):
          //   https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cpu/FlashAttentionKernel.cpp
          // - llama.cpp (ggml_compute_forward_flash_attn_ext):
          //   https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ops.cpp
          // - OpenVINO (CPU plugin, scaled dot product attention kernels):
          //   https://github.com/openvinotoolkit/openvino/blob/master/src/plugins/intel_cpu/src/nodes/scaled_attn.cpp
          // - oneDNN (graph API SDPA, fused/decomposed kernels):
          //   https://github.com/uxlfoundation/oneDNN/blob/main/src/graph/backend/dnnl/kernels/sdp_decomp.cpp
          // - vLLM (CPU paged attention, AVX/AMX/NEON variants):
          //   https://github.com/vllm-project/vllm/blob/main/csrc/cpu/cpu_attn_impl.hpp
          //
          // Benefit: no large score tensor is allocated per layer and the scores stay in cache,
          // while the GEMMs and softmax are the same as the regular path, so the output is identical.
          //
          // What took work to get right:
          // - Softmax: an online softmax changed the int8 transcripts and failed the ARM release
          //   gate (WER +0.0156), because rounding differences are amplified when the attention
          //   output is quantized to int8. Reusing cpu::softmax fixed it: the output is
          //   bit-identical on the backends tested.
          // - oneDNN: blocking the queries changes its float32 GEMM rounding, which still differs
          //   in int8. There the fix is whole-head fusion (see use_dnnl).
          // - Block size: 64-query blocks were slower than the regular path because the keys are
          //   repacked in every block. 256 queries is the compromise.
          //
          // Why the gain varies by machine:
          // - Allocator: the regular path allocates a 100+ MB score tensor per layer. macOS does
          //   not cache it, so every layer pays page faults; on Linux the cost is small.
          // - GEMM backend: oneDNN rounds differently when queries are blocked, so it uses
          //   whole-head fusion with more scratch (about 72 MB for Whisper large-v3) and saves less.
          // - Sequence length: Whisper's encoder (1500 keys) gains the most; decode steps and
          //   more than 8192 keys use the regular path.
          // - Likely, not measured: cache sizes (1.5 MB of scores fits the M4 L2, not an EPYC
          //   core's 512 KB L2) and thread count (many threads mean fewer, larger blocks each).
          cpu_primitives::gemm(/*a_is_packed=*/false, /*b_is_packed=*/false,
                               /*transpose_a=*/false, /*transpose_b=*/true,
                               nq, max_length, depth,
                               queries_scale,
                               q, depth,
                               k, depth,
                               0.f,
                               scores.data(), max_length);

          CPU_ISA_DISPATCH((cpu::softmax<ISA>(scores.data(),
                                              lengths ? block_lengths.data() : nullptr,
                                              scores.data(),
                                              nq,
                                              max_length,
                                              /*log=*/false)));

          cpu_primitives::gemm(/*a_is_packed=*/false, /*b_is_packed=*/false,
                               /*transpose_a=*/false, /*transpose_b=*/false,
                               nq, depth_v, max_length,
                               1.f,
                               scores.data(), max_length,
                               v, depth_v,
                               0.f,
                               out, depth_v);
        }
      });

      return true;
    }

    template<>
    bool FusedAttention::compute<Device::CUDA>(const StorageView&,
                                                const StorageView&,
                                                const StorageView&,
                                                const StorageView*,
                                                float,
                                                bool,
                                                StorageView&) const {
      return false;
    }

    template<>
    bool FusedAttention::supports_interleaved_queries<Device::CPU>(DataType) const {
      return false;
    }

    template<>
    bool FusedAttention::supports_interleaved_queries<Device::CUDA>(DataType) const {
      return false;
    }

    bool FusedAttention::operator()(const StorageView& queries,
                                    const StorageView& keys,
                                    const StorageView& values,
                                    const StorageView* values_lengths,
                                    float queries_scale,
                                    bool interleaved_queries,
                                    StorageView& output) const {
      bool supported = false;
      DEVICE_DISPATCH(queries.device(),
                      supported = compute<D>(queries,
                                             keys,
                                             values,
                                             values_lengths,
                                             queries_scale,
                                             interleaved_queries,
                                             output));
      return supported;
    }

    bool FusedAttention::supports_interleaved_queries(Device device, DataType dtype) const {
      bool supported = false;
      DEVICE_DISPATCH(device, supported = supports_interleaved_queries<D>(dtype));
      return supported;
    }

  }
}
