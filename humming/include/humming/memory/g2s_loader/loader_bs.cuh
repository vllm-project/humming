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
  static constexpr bool kExpandCodes = Ctx::kExpandWeightScaleCodes;
  static_assert(!kExpandCodes || (Ctx::kWeightScaleCodeBits && kUseWarpSpec && !Ctx::kUseTmaBS));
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

  // Scale codes are packed into bytes; each stored element then covers several scales.
  static constexpr uint32_t kCodeBits = Ctx::kWeightScaleCodeBits;
  static constexpr uint32_t kCodeOffset = Ctx::kWeightScaleCodeOffset;
  static_assert(!kCodeBits || (Ctx::kIsGroupWeightScale && !kUseBlockScaledMma));
  static constexpr uint32_t kScaleBits = kCodeBits ? kCodeBits : ElementBS::kBits;
  static constexpr uint32_t kElementBits = kCodeBits ? 8 : ElementBS::kBits;
  static constexpr uint32_t kStagedScaleBits = kExpandCodes ? ElementBS::kBits : kScaleBits;
  static constexpr uint32_t kSmemStride = CEIL_DIV(BlockShape::N, kGroupSizeN) * kStagedScaleBits / 32 / 4;
  static constexpr uint32_t kGmemBlockStride = CEIL_DIV(BlockShape::N, kGroupSizeN) * kScaleBits / 32 / 4;
  static constexpr uint32_t kGmemStride = ProblemShape::N * kScaleBits / 32 / 4;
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
    if constexpr (kExpandCodes) load_expanded_codes(smem_addr, mbar_ptr);
    else if constexpr (kUseTma) load_tma<kCtaGroupSize>(smem_addr, mbar_ptr);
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

  // Expands the codes of one 16-scale chunk into its 16 kernel scale bytes.
  CUDA_INLINE static uint4 expand_codes(uint2 codes) {
    uint32_t words[4];
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < 4; i++) {
      const uint32_t bit = i * 4 * kCodeBits;
      const uint32_t code_word = bit < 32 ? codes.x : codes.y;
      const uint32_t x = (code_word >> (bit % 32)) & ((1u << (4 * kCodeBits)) - 1);
      uint32_t bytes;
      if constexpr (kCodeBits == 2) bytes = (x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303;
      else bytes = __byte_perm(x, x >> 4, 0x5140) & 0x0F0F0F0F;
      words[i] = bytes + kCodeOffset * 0x01010101;
    }
    return make_uint4(words[0], words[1], words[2], words[3]);
  }

  static constexpr uint32_t kChunksPerRow = BlockShape::N / 16;
  static constexpr uint32_t kNumCodeChunks = kChunksPerRow * kNumGroups;
  static constexpr uint32_t kCodeChunksPerThread = CEIL_DIV(kNumCodeChunks, kNumLoadThreads);
  uint2 pending_codes[kExpandCodes ? kCodeChunksPerThread : 1];
  uint32_t pending_smem_addr = 0;
  uint64_t *pending_mbar = nullptr;

  // Stores the expanded scales of the previous stage, whose codes had a stage to arrive,
  // then arrives on that stage's barrier.
  CUDA_INLINE void flush() {
    if constexpr (kExpandCodes) {
      if (pending_mbar == nullptr) return;
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < kCodeChunksPerThread; i++) {
        const uint32_t chunk = ctx.load_thread_id() + i * kNumLoadThreads;
        if (kNumCodeChunks % kNumLoadThreads == 0 || chunk < kNumCodeChunks)
          st_shared_val<uint4>(pending_smem_addr + chunk * 16, expand_codes(pending_codes[i]));
      }
      mbarrier_arrive(pending_mbar);
      pending_mbar = nullptr;
    }
  }

  // Consumers wait for the next stage before freeing one, so both must be stored before waiting on it.
  CUDA_INLINE void flush_before_wait(uint32_t stage_id) {
    if constexpr (kExpandCodes) {
      const bool is_pending = pending_smem_addr == ctx.smem_stage_bs_addr(stage_id);
      if (is_pending || pending_smem_addr == ctx.smem_stage_bs_addr((stage_id + 1) % Ctx::kNumStages)) flush();
    }
  }

  // Fetches the codes of this stage into registers; the next load or flush() stores them.
  CUDA_INLINE
  void load_expanded_codes(uint32_t smem_addr, void *mbar_ptr) {
    static_assert(ProblemShape::N % BlockShape::N == 0);
    constexpr uint32_t kChunkCodeBytes = 16 * kCodeBits / 8;
    flush();
    const uint8_t *gmem_bytes = reinterpret_cast<const uint8_t *>(gmem_ptr);
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < kCodeChunksPerThread; i++) {
      const uint32_t chunk = ctx.load_thread_id() + i * kNumLoadThreads;
      const uint32_t group = chunk / kChunksPerRow;
      const uint32_t col = chunk % kChunksPerRow;
      pending_codes[i] = make_uint2(0, 0);
      const bool is_valid_chunk = kNumCodeChunks % kNumLoadThreads == 0 || chunk < kNumCodeChunks;
      if (is_valid_chunk && row_offset + group - expert_row_start < kProblemNumGroups) {
        const uint8_t *src = gmem_bytes + group * kGmemStride * 16 + col * kChunkCodeBytes;
        if constexpr (kCodeBits == 2) pending_codes[i].x = __ldg(reinterpret_cast<const uint32_t *>(src));
        else pending_codes[i] = __ldg(reinterpret_cast<const uint2 *>(src));
      }
    }
    pending_smem_addr = smem_addr;
    pending_mbar = reinterpret_cast<uint64_t *>(mbar_ptr);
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
          gmem_ptr, smem_addr, row_offset - expert_row_start, col_offset * kElementBits / 8, kProblemNumGroups, kGmemStride);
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
      // In 16-element chunks of the stored tensor.
      col_offset = n_block_id * (BlockShape::N * kScaleBits / kElementBits / 16);
    }

    uint32_t gmem_offset;
    if constexpr (kUseMxScale) {
      gmem_offset = row_offset * kMxGmemStride + n_block_id * kMxSmemStride;
    } else {
      gmem_offset = row_offset * kGmemStride + n_block_id * kGmemBlockStride;
    }
    gmem_ptr = gmem_ptr_raw + gmem_offset;
  }
};
