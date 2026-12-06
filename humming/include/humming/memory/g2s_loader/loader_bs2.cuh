#pragma once

#include <humming/utils/all.cuh>


template <class Ctx>
class G2SMemoryLoaderBS2 {
private:
  using ProblemShape = typename Ctx::ProblemShape;
  using BlockShape = typename Ctx::BlockShape;

  static constexpr bool kUseTma = Ctx::kUseTmaBS2;
  static constexpr bool kUseCpAsync = Ctx::kUseCpAsync;
  static constexpr uint32_t kNumLoadThreads = Ctx::kNumLoadThreads;
  static constexpr uint32_t kLoadThreadOffset = Ctx::kLoadThreadOffset;

  static constexpr uint32_t kSmemStride = BlockShape::N * 16 / 32 / 4;
  static constexpr uint32_t kGmemStride = ProblemShape::N * 16 / 32 / 4;
  static constexpr uint32_t kNumInt4s = kSmemStride;

public:
  Ctx &ctx;
  const CUtensorMap *tensor_map_ptr;
  const int4 *gmem_ptr_raw;
  const int4 *gmem_ptr;

  uint32_t expert_index;
  uint32_t column_offset;

  CUDA_INLINE
  G2SMemoryLoaderBS2(Ctx &ctx) : ctx(ctx) {
    const void *ptr = ctx.params.bs2;
    if constexpr (kUseTma) {
      tensor_map_ptr = reinterpret_cast<const CUtensorMap *>(ptr);
    } else {
      gmem_ptr_raw = reinterpret_cast<const int4 *>(ptr);
    }
  }

  CUDA_INLINE
  void load_channel(void *mbar_ptr) {
    if constexpr (Ctx::kIsChannelWeightScale2) {
      uint32_t smem_addr = cast_smem_ptr_to_uint(ctx.smem.bs2_c);
      if constexpr (kUseTma) load_tma(smem_addr, mbar_ptr);
      else load_legacy(smem_addr);
    }
  }

  CUDA_INLINE
  void load_tma(uint32_t smem_addr, void *mbar_ptr) {
    if (ctx.load_thread_id() == 0) tma_load_3d(tensor_map_ptr, smem_addr, mbar_ptr, 0, column_offset / 4, expert_index);
  }

  CUDA_INLINE
  void prefetch_tma() {
    if constexpr (kUseTma) {
      if (ctx.load_thread_id() == 0) tma_prefetch_3d(tensor_map_ptr, 0, column_offset / 4, expert_index);
    }
  }

  CUDA_INLINE
  void load_legacy(uint32_t smem_addr) {
    if constexpr (ProblemShape::N % BlockShape::N == 0) {
      legacy_load_1d<kUseCpAsync, kNumInt4s, kNumLoadThreads, kLoadThreadOffset>(gmem_ptr, smem_addr);
    } else {
      legacy_load_2d_zfill<kUseCpAsync, kNumInt4s, kNumLoadThreads, kGmemStride, kSmemStride, kLoadThreadOffset>(
          gmem_ptr, smem_addr, 0, column_offset, 1, kGmemStride);
    }
  }

  CUDA_INLINE
  void seek(uint32_t expert_id, uint32_t n_block_id) {
    expert_index = expert_id;
    column_offset = n_block_id * kSmemStride;
    uint32_t gmem_offset = expert_id * kGmemStride + n_block_id * kSmemStride;
    gmem_ptr = gmem_ptr_raw + gmem_offset;
  }
};
