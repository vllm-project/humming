#pragma once

#include <humming/utils/all.cuh>


template <class Ctx>
class G2SMemoryLoaderBS {
private:
  using MmaOpClass = typename Ctx::MmaOpClass;
  using ProblemShape = typename Ctx::ProblemShape;
  using BlockShape = typename Ctx::BlockShape;
  using ElementBS = typename Ctx::ElementBS;

  static constexpr bool kUseBlockScaledMma = Ctx::kUseBlockScaledMma;
  static constexpr bool kUseWarpSpec = Ctx::kUseWarpSpec;
  static constexpr bool kUseTma = Ctx::kUseTmaBS;
  static constexpr bool kEvictWeightsFirst = Ctx::kUseUmmaSplitLoads && Ctx::kRasterGroupM > 1;
  static constexpr bool kUseCpAsync = Ctx::kUseCpAsync;
  static constexpr uint32_t kNumLoadThreads = Ctx::kNumLoadThreads;
  static constexpr uint32_t kLoadThreadOffset = Ctx::kLoadThreadOffset;

  static constexpr bool kIsChannel = Ctx::kIsChannelWeightScale;
  static constexpr bool kIsGroup = Ctx::kIsGroupWeightScale;
  static constexpr bool kIsBlock = Ctx::kIsBlockWeightScale;
  static constexpr bool kIsGroupOrBlock = kIsGroup || kIsBlock;
  static constexpr bool kUseMxScale = kUseBlockScaledMma && kIsGroupOrBlock;
  static constexpr uint32_t kGroupSize = Ctx::kWeightScaleGroupSize > 0 ? Ctx::kWeightScaleGroupSize : ProblemShape::K;
  static constexpr uint32_t kGroupSizeN = kIsBlock ? Ctx::kWeightScaleGroupSizeN : 1;

  static constexpr uint32_t kSmemStride = CEIL_DIV(BlockShape::N, kGroupSizeN) * ElementBS::kBits / 32 / 4;
  static constexpr uint32_t kGmemStride = ProblemShape::N * ElementBS::kBits / 32 / 4;
  static constexpr uint32_t kProblemNumGroups = CEIL_DIV(ProblemShape::K, kGroupSize);
  static constexpr uint32_t kGmemExpertStride = kGmemStride * kProblemNumGroups;
  static constexpr uint32_t kNumGroups = kIsChannel ? 1 : CEIL_DIV(BlockShape::K, kGroupSize);
  static constexpr uint32_t kNumInt4s = kSmemStride * kNumGroups;
  static constexpr uint32_t kLoadsPerGroup = kIsChannel ? 1 : CEIL_DIV(kGroupSize, BlockShape::K);

  static constexpr uint32_t kPartMmaShapeK = 256 / MmaOpClass::kATypeBits;
  static constexpr uint32_t kMxScaleVec = kPartMmaShapeK / kGroupSize;
  static constexpr bool kUseUmmaScale = Ctx::kUseUmma && kUseMxScale;
  static constexpr uint32_t kUmmaScaleN = MAX(BlockShape::N, 128);
  static constexpr uint32_t kMxTmaWidth = kUseUmmaScale ? kUmmaScaleN : BlockShape::N / (kMxScaleVec == 1 ? 2 : 1);
  static constexpr uint32_t kMxSmemStride = kUseUmmaScale ? kUmmaScaleN / 4 : BlockShape::N / (kMxScaleVec == 1 ? 8 : 4);
  static constexpr uint32_t kMxGmemStride = kUseUmmaScale ? CEIL_DIV(ProblemShape::N, 128) * 32 : ProblemShape::N / (kMxScaleVec == 1 ? 8 : 4);
  static constexpr uint32_t kPackedGroupsPerRow = kUseUmmaScale ? 4 : (kMxScaleVec == 1 ? 2 : 4);
  static constexpr uint32_t kRowsPerExpert = kUseMxScale ? CEIL_DIV(kProblemNumGroups, kPackedGroupsPerRow) : kProblemNumGroups;
  static constexpr uint32_t kMxGmemExpertStride = kMxGmemStride * kRowsPerExpert;
  static constexpr uint32_t kMxNumInt4s = kUseUmmaScale ? kMxSmemStride * CEIL_DIV(kNumGroups, 4) : kMxSmemStride * kNumGroups / (kMxScaleVec == 1 ? 2 : 4);

public:
  Ctx &ctx;
  const CUtensorMap *tensor_map_ptr;
  const int4 *gmem_ptr_raw;
  const int4 *gmem_ptr;

  uint32_t row_offset = 0;
  uint32_t expert_index;
  uint32_t expert_row_start;
  uint32_t col_offset;
  uint32_t counter = 0;
  uint32_t scale_group_offset = 0;

  // Gathered K: position in the current expert's row list.
  uint32_t gathered_expert = 0;
  uint32_t gathered_n_block = 0;
  uint32_t gathered_k_block = 0;

  // Copies the scale groups [groups.x, groups.y] of the tile's 16-bit scale block
  // (this tile's BlockN scales each) with cp.async, at their group positions. The
  // copy joins the first stage's group.
  CUDA_INLINE void load_gathered_tile(uint2 groups) {
    static_assert(kIsGroup && !kUseMxScale && !kUseTma && kUseCpAsync && ElementBS::kBits == 16);
    constexpr uint32_t kRowInt4s = BlockShape::N * ElementBS::kBits / 128;
    const uint32_t first_int4 = groups.x * kRowInt4s;
    const uint32_t end_int4 = (groups.y + 1) * kRowInt4s;
    const int4 *source = gmem_ptr_raw + gathered_expert * kGmemExpertStride + gathered_n_block * kRowInt4s;
    int4 *destination = ctx.smem.gk_tile_dq_bs;
    for (uint32_t i = first_int4 + ctx.load_thread_id(); i < end_int4; i += kNumLoadThreads)
      legacy_load<kUseCpAsync>(source + i / kRowInt4s * kGmemStride + i % kRowInt4s, destination + i);
  }

  CUDA_INLINE
  G2SMemoryLoaderBS(Ctx &ctx) : ctx(ctx) {
    const void *ptr = ctx.params.bs;
    if constexpr (kUseTma) {
      tensor_map_ptr = reinterpret_cast<const CUtensorMap *>(ptr);
    } else {
      gmem_ptr_raw = reinterpret_cast<const int4 *>(ptr);
    }
  }

  template <bool kShouldAdvance = true, uint32_t kCtaGroupSize = 1>
  CUDA_INLINE void load_at(uint32_t smem_addr, void *mbar_ptr) {
    counter = kLoadsPerGroup != 1 ? (counter + 1) % kLoadsPerGroup : 0;
    if constexpr (kUseTma) load_tma<kCtaGroupSize>(smem_addr, mbar_ptr);
    else load_legacy(smem_addr);
    if constexpr (kShouldAdvance) advance();
  };

  template <bool kShouldAdvance = true, uint32_t kCtaGroupSize = 1>
  CUDA_INLINE void load(uint32_t stage_id, void *mbar_ptr) {
    load_at<kShouldAdvance, kCtaGroupSize>(ctx.smem_stage_bs_addr(stage_id), mbar_ptr);
  };

  CUDA_INLINE void load_channel(void *mbar_ptr) {
    if constexpr (Ctx::kIsChannelWeightScale) {
      load_at<false, 1>(ctx.smem_channel_bs_addr(), mbar_ptr);
    }
  };

  template <uint32_t kCtaGroupSize = 1>
  CUDA_INLINE void load_tma(uint32_t smem_addr, void *mbar_ptr) {
    if (ctx.load_thread_id() == 0) {
      uint32_t row = row_offset - expert_row_start;
      if constexpr (!kUseMxScale) tma_load_4d<1, kEvictWeightsFirst, kCtaGroupSize>(tensor_map_ptr, smem_addr, mbar_ptr, 0, col_offset, row, expert_index);
      else if constexpr (kMxTmaWidth > 256) tma_load_4d<1, false, kCtaGroupSize>(tensor_map_ptr, smem_addr, mbar_ptr, 0, col_offset / 8, row, expert_index);
      else tma_load_3d<1, false, kCtaGroupSize>(tensor_map_ptr, smem_addr, mbar_ptr, col_offset, row, expert_index);
    }
  }

  CUDA_INLINE
  void prefetch_tma() {
    if constexpr (kUseTma) {
      if (ctx.load_thread_id() == 0) {
        uint32_t row = row_offset - expert_row_start;
        if constexpr (!kUseMxScale) tma_prefetch_4d(tensor_map_ptr, 0, col_offset, row, expert_index);
        else if constexpr (kMxTmaWidth > 256) tma_prefetch_4d(tensor_map_ptr, 0, col_offset / 8, row, expert_index);
        else tma_prefetch_3d(tensor_map_ptr, col_offset, row, expert_index);
      }
    }
  }

  CUDA_INLINE
  void load_legacy(uint32_t smem_addr) {
    if constexpr (kIsBlock) {
      constexpr uint32_t kLoadStride = CEIL_DIV(ProblemShape::N, kGroupSizeN);
      constexpr uint32_t kNW = CEIL_DIV(BlockShape::N, kGroupSizeN);
      constexpr uint32_t kNumScales = CEIL_DIV(BlockShape::K, kGroupSize) * kNW;
      static_assert(kNumScales <= kNumLoadThreads);
      const uint32_t thread_id = ctx.load_thread_id();
      if (thread_id < kNumScales) {
        const uint32_t *gmem_ptr_load = reinterpret_cast<const uint32_t *>(gmem_ptr_raw);
        uint32_t gmem_row = row_offset + thread_id / kNW;
        uint32_t gmem_col = col_offset + thread_id % kNW;
        bool valid = gmem_row - expert_row_start < kProblemNumGroups && gmem_col < kLoadStride;
        legacy_load_zfill<kUseCpAsync>(&gmem_ptr_load[gmem_row * kLoadStride + gmem_col], smem_addr + thread_id * sizeof(uint32_t), valid);
      }
    } else if constexpr (kUseMxScale && ProblemShape::N % BlockShape::N == 0 && ProblemShape::K % BlockShape::K == 0) {
      legacy_load_2d<kUseCpAsync, kMxNumInt4s, kNumLoadThreads, kMxGmemStride, kMxSmemStride, kLoadThreadOffset>(gmem_ptr, smem_addr);
    } else if constexpr (kUseMxScale) {
      legacy_load_2d_zfill<kUseCpAsync, kMxNumInt4s, kNumLoadThreads, kMxGmemStride, kMxSmemStride, kLoadThreadOffset>(
          gmem_ptr, smem_addr, row_offset - expert_row_start, col_offset / 4, kRowsPerExpert, kMxGmemStride);
    } else if constexpr (ProblemShape::N % BlockShape::N == 0 && ProblemShape::K % BlockShape::K == 0) {
      legacy_load_2d<kUseCpAsync, kNumInt4s, kNumLoadThreads, kGmemStride, kSmemStride, kLoadThreadOffset>(gmem_ptr, smem_addr);
    } else {
      legacy_load_2d_zfill<kUseCpAsync, kNumInt4s, kNumLoadThreads, kGmemStride, kSmemStride, kLoadThreadOffset>(
          gmem_ptr, smem_addr, row_offset - expert_row_start, col_offset * ElementBS::kBits / 8, kProblemNumGroups, kGmemStride);
    }
  }

  CUDA_INLINE
  void advance() {
    if constexpr (kUseUmmaScale) {
      scale_group_offset += kNumGroups;
      uint32_t next_row = scale_group_offset / 4;
      gmem_ptr += (next_row - row_offset) * kMxGmemStride;
      row_offset = next_row;
    } else if constexpr (kUseMxScale) {
      row_offset += kNumGroups / (kMxScaleVec == 1 ? 2 : 4);
      gmem_ptr += kMxGmemStride * kNumGroups / (kMxScaleVec == 1 ? 2 : 4);
    } else if (kIsGroupOrBlock && (kLoadsPerGroup == 1 || counter == 0)) {
      row_offset += kNumGroups;
      gmem_ptr += kGmemStride * kNumGroups;
    }
  }

  CUDA_INLINE
  void seek(uint32_t expert_id, uint32_t n_block_id, uint32_t k_block_id) {
    if constexpr (Ctx::kUseGatheredK) {
      gathered_expert = expert_id;
      gathered_n_block = n_block_id;
      gathered_k_block = k_block_id;
      return;
    }
    counter = k_block_id % kLoadsPerGroup;
    expert_index = expert_id;
    expert_row_start = expert_id * kRowsPerExpert;
    if constexpr (kUseUmmaScale) {
      scale_group_offset = CEIL_DIV(kProblemNumGroups, 4) * 4 * expert_id + k_block_id * kNumGroups;
      row_offset = scale_group_offset / 4;
      col_offset = n_block_id * BlockShape::N / 128 * 128;
      gmem_ptr = gmem_ptr_raw + row_offset * kMxGmemStride + col_offset / 4;
      return;
    }
    if constexpr (kUseMxScale) {
      row_offset = kProblemNumGroups / (kMxScaleVec == 1 ? 2 : 4) * expert_id;
    } else {
      row_offset = kProblemNumGroups * expert_id;
    }

    if constexpr (kIsGroupOrBlock) {
      if constexpr (kUseMxScale) {
        row_offset += k_block_id * (kNumGroups / (kMxScaleVec == 1 ? 2 : 4));
      } else if constexpr (BlockShape::K >= kGroupSize) {
        row_offset += k_block_id * kNumGroups;
      } else {
        row_offset += (k_block_id * BlockShape::K) / kGroupSize;
      }
    }

    if constexpr (kUseMxScale) {
      col_offset = n_block_id * (BlockShape::N / (kMxScaleVec == 1 ? 2 : 1));
    } else if constexpr (kIsBlock) {
      col_offset = (n_block_id * BlockShape::N) / kGroupSizeN;
    } else {
      col_offset = n_block_id * (BlockShape::N / 16);
    }

    uint32_t gmem_offset;
    if constexpr (kUseMxScale) {
      gmem_offset = row_offset * kMxGmemStride + n_block_id * kMxSmemStride;
    } else {
      gmem_offset = row_offset * kGmemStride + n_block_id * kSmemStride;
    }
    gmem_ptr = gmem_ptr_raw + gmem_offset;
  }
};
