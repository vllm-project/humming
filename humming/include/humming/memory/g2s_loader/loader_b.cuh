#pragma once

#include <humming/utils/all.cuh>


template <class Ctx>
class G2SMemoryLoaderB {
private:
  using ProblemShape = typename Ctx::ProblemShape;
  using PadShape = typename Ctx::PadShape;
  using SharedStorage = typename Ctx::SharedStorage;
  using BlockShape = typename Ctx::BlockShape;
  using ElementA = typename Ctx::ElementA;
  using ElementQB = typename Ctx::ElementQB;

  static constexpr bool kUseWarpSpec = Ctx::kUseWarpSpec;
  static constexpr bool kUseTma = Ctx::kUseTmaB;
  static constexpr bool kUseCpAsync = Ctx::kUseCpAsync;
  static constexpr bool kUseAiu = USE_PPU && kUseCpAsync && !kUseTma;
  static constexpr uint32_t kNumLoadThreads = Ctx::kNumLoadThreads;
  static constexpr uint32_t kLoadThreadOffset = Ctx::kLoadThreadOffset;
  static constexpr uint32_t kMultiCastSizeB = Ctx::kMultiCastSizeB;
  // M-grouped traversal reuses B immediately across neighboring CTAs. Avoid
  // retaining streamed weights at the expense of A's reuse across N tiles.
  static constexpr bool kEvictWeightsFirst = (Ctx::kUseUmmaSplitLoads && Ctx::kRasterGroupM > 1) || Ctx::kEvictWeightsFirst;

  static constexpr uint32_t kWeightShapeN = Ctx::kWeightShapeN;
  static constexpr uint32_t kWeightShapeK = Ctx::kWeightShapeK;
  // The scheduler retains every CTA in the last N cluster, including padding-only CTAs.
  static constexpr uint32_t kClusterShapeN = BlockShape::N * Ctx::kMultiCastSizeA * Ctx::kUmmaCtaGroupSize;
  static constexpr uint32_t kCoveredShapeN = CEIL_DIV(ProblemShape::N - PadShape::N, kClusterShapeN) * kClusterShapeN;
  static constexpr uint32_t kCoveredShapeK = Ctx::kNumKBlocks * BlockShape::K;
  static constexpr bool kNeedsBoundsCheck = kWeightShapeN < kCoveredShapeN || kWeightShapeK < kCoveredShapeK;
  static constexpr uint32_t kWeightSmemBits = SharedStorage::kWeightSmemBits;
  static constexpr uint32_t kSwizzleBytes = MIN(128u, SharedStorage::kWeightStageK *kWeightSmemBits / 8);
  static constexpr uint32_t kSwizzleK = kSwizzleBytes * 8 / kWeightSmemBits;
  static constexpr uint32_t kPackSizeK = Ctx::kUsePackedKLayout ? 64 : (256 / ElementA::kBits);
  static constexpr uint32_t kSmemStride = BlockShape::N * kPackSizeK * ElementQB::kBits / 32 / 4;
  static constexpr uint32_t kGmemStride = kWeightShapeN * kPackSizeK * ElementQB::kBits / 32 / 4;
  static constexpr uint32_t kGmemExpertStride = kWeightShapeN * kWeightShapeK * ElementQB::kBits / 32 / 4;
  static constexpr uint32_t kNumInt4s = kSmemStride * BlockShape::K / kPackSizeK;
  static constexpr bool kCanPrecomputeBounds = kUseCpAsync && !kUseTma && !kUseAiu && kNeedsBoundsCheck;
  static constexpr bool kUsePackedBounds = kCanPrecomputeBounds && !Ctx::kUseRawWeight && !Ctx::kUseFlatWeight && kNumLoadThreads % kSmemStride == 0;

  static constexpr uint32_t kFlatChunkRows = MIN(64u, BlockShape::N);
  static constexpr uint32_t kFlatTileInt4s = kFlatChunkRows * BlockShape::K * ElementQB::kBits / 128;
  // Each load iteration covers whole columns, and each chunk takes a whole number of iterations.
  static constexpr bool kHasAlignedFlatLoads = kNumLoadThreads % kFlatChunkRows == 0 && kFlatTileInt4s % kNumLoadThreads == 0;
  static constexpr bool kUsePrecomputedFlatBounds = kCanPrecomputeBounds && Ctx::kUseFlatWeight && kHasAlignedFlatLoads;

public:
  Ctx &ctx;
  const CUtensorMap *tensor_map_ptr;
  const int4 *gmem_ptr_raw;
  const int4 *gmem_ptr;

  uint32_t expert_index;
  uint32_t row_offset;
  uint32_t col_offset;
  // For whole rows/chunks per load group, thread-local bounds only change on seek/advance.
  bool is_valid_n;
  int32_t remaining_k_rows;
  int32_t remaining_k_chunks;
  int32_t remaining_n_chunks;
  uint32_t cluster_rank = blockIdx.x % kMultiCastSizeB;

  // Gathered K: position in the current expert's row list.
  uint32_t gathered_expert = 0;
  uint32_t gathered_n_block = 0;
  uint32_t gathered_k_block = 0;
  // Row indices of the next stage this thread loads (see stage_gathered_rows).
  uint32_t staged_rows[CEIL_DIV(BlockShape::K * BlockShape::N * ElementQB::kBits / 128, kNumLoadThreads)];

  CUDA_INLINE
  G2SMemoryLoaderB(Ctx &ctx) : ctx(ctx) {
    const void *ptr = ctx.params.b;
    if constexpr (kUseTma) {
      tensor_map_ptr = reinterpret_cast<const CUtensorMap *>(ptr);
    } else {
      gmem_ptr_raw = reinterpret_cast<const int4 *>(ptr);
    }
  }

  template <bool kShouldAdvance = true>
  CUDA_INLINE void load(uint32_t stage_id, void *mbar_ptr) {
    const uint32_t smem_addr = ctx.smem_stage_b_addr(stage_id);
    if constexpr (Ctx::kUseFlatWeight && !kUseTma) load_flat(smem_addr);
    else if constexpr (Ctx::kUseRawWeight && !kUseTma) load_raw(smem_addr);
    else if constexpr (kUseAiu) load_aiu(smem_addr);
    else if constexpr (kUseTma) load_tma(smem_addr, mbar_ptr);
    else load_legacy(smem_addr);
    if constexpr (kShouldAdvance) advance();
  }

  CUDA_INLINE
  void load_aiu(uint32_t smem_addr) {
    uint32_t warp_id = ctx.load_thread_id() / 32;
    if (warp_id == 0) {
      aiu_load_gmem_linear_3d(
          gmem_ptr, smem_addr,
          kWeightShapeK / kPackSizeK, kWeightShapeN / 32, kPackSizeK * ElementQB::kBits,
          row_offset, col_offset / ElementQB::kBits, 0,
          BlockShape::K / kPackSizeK, BlockShape::N / 32, kPackSizeK * ElementQB::kBits);
    }
  }

  CUDA_INLINE
  void load_tma(uint32_t smem_addr, void *mbar_ptr) {
    if (ctx.load_thread_id() == 0) {
      if constexpr (Ctx::kUseFlatWeight) {
        constexpr uint32_t kWarpN = Ctx::kUseWgmmaSs ? Ctx::WarpShape::N : 16;
        if (cluster_rank == 0)
          tma_load_5d<kMultiCastSizeB, kEvictWeightsFirst>(tensor_map_ptr, smem_addr, mbar_ptr,
              0, col_offset / kWarpN, 0, row_offset * ElementQB::kBits / 128, expert_index);
      } else if constexpr (Ctx::kUseRawWeight) {
        constexpr uint32_t kCoordinateBits = SharedStorage::kExpandUmmaWeight ? 1 : 32 / ElementQB::kBits;
        uint32_t start_k = kCoordinateBits == 1 ? row_offset / 128 * 128 : row_offset;
        PRAGMA_UNROLL
        for (uint32_t k = 0; k < SharedStorage::kWeightStageK; k += kSwizzleK) {
          PRAGMA_UNROLL
          for (uint32_t n = 0; n < SharedStorage::kWeightStageN; n += 256) {
            uint32_t byte_offset = (k / kSwizzleK * SharedStorage::kWeightStageN + n) * kSwizzleBytes;
            if (cluster_rank == 0) {
              if constexpr (Ctx::kNumExperts > 1)
                tma_load_3d<kMultiCastSizeB, kEvictWeightsFirst, Ctx::kUseUmmaCooperativeTma ? 2 : 1>(
                    tensor_map_ptr, smem_addr + byte_offset, mbar_ptr, (start_k + k) / kCoordinateBits, col_offset + n, expert_index);
              else
                tma_load_2d<kMultiCastSizeB, kEvictWeightsFirst, Ctx::kUseUmmaCooperativeTma ? 2 : 1>(
                    tensor_map_ptr, smem_addr + byte_offset, mbar_ptr, (start_k + k) / kCoordinateBits, col_offset + n);
            }
          }
        }
      } else if constexpr (kMultiCastSizeB == 1) {
        if constexpr (Ctx::kNumExperts > 1)
          tma_load_4d<1, kEvictWeightsFirst, Ctx::kUseUmmaCooperativeTma ? 2 : 1>(tensor_map_ptr, smem_addr, mbar_ptr, 0, col_offset, row_offset, expert_index);
        else
          tma_load_3d<1, kEvictWeightsFirst, Ctx::kUseUmmaCooperativeTma ? 2 : 1>(tensor_map_ptr, smem_addr, mbar_ptr, 0, col_offset, row_offset);
      } else if (cluster_rank == 0) {
        if constexpr (Ctx::kNumExperts > 1) tma_load_4d<kMultiCastSizeB>(tensor_map_ptr, smem_addr, mbar_ptr, 0, col_offset, row_offset, expert_index);
        else tma_load_3d<kMultiCastSizeB>(tensor_map_ptr, smem_addr, mbar_ptr, 0, col_offset, row_offset);
      }
    }
  }

  CUDA_INLINE
  void prefetch_tma() {
    if constexpr (kUseTma && kMultiCastSizeB == 1) {
      if (ctx.load_thread_id() == 0) {
        if constexpr (!Ctx::kUseRawWeight && !Ctx::kUseFlatWeight) {
          if constexpr (Ctx::kNumExperts > 1) tma_prefetch_4d(tensor_map_ptr, 0, col_offset, row_offset, expert_index);
          else tma_prefetch_3d(tensor_map_ptr, 0, col_offset, row_offset);
        }
      }
    }
  }

  CUDA_INLINE static uint32_t permute_wgmma_ss_row(uint32_t row) {
    constexpr uint32_t kWarpN = Ctx::WarpShape::N;
    constexpr uint32_t kGroupN = 4 * kWarpN;
    uint32_t row_in_group = row % kGroupN;
    return row / kGroupN * kGroupN +
           row_in_group % kWarpN / 16 * 64 + row_in_group / kWarpN * 16 + row_in_group % 16;
  }

  CUDA_INLINE
  void load_raw(uint32_t smem_addr) {
    if constexpr (kUseAiu) return load_raw_aiu(smem_addr);
    static_assert(ElementA::kBits == ElementQB::kBits);
    constexpr uint32_t kRowInt4s = BlockShape::K * ElementQB::kBits / 128;
    constexpr uint32_t kGlobalRowInt4s = kWeightShapeK * ElementQB::kBits / 128;
    constexpr uint32_t kSwizzleInt4s = kSwizzleBytes / sizeof(int4);
    uint32_t smem_base = smem_addr / 128;
    bool is_full_n_tile = col_offset + BlockShape::N <= kWeightShapeN;
    bool is_full_k_tile = row_offset + BlockShape::K <= kWeightShapeK;
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < CEIL_DIV(BlockShape::N * kRowInt4s, kNumLoadThreads); ++i) {
      uint32_t index = i * kNumLoadThreads + ctx.load_thread_id();
      uint32_t row = index / kRowInt4s;
      uint32_t col = index % kRowInt4s;
      uint32_t offset = (col / kSwizzleInt4s * BlockShape::N + row) * kSwizzleInt4s + col % kSwizzleInt4s;
      uint32_t swizzled_offset = offset ^ ((smem_base + offset / 8) % kSwizzleInt4s);
      if constexpr (kNeedsBoundsCheck) {
        bool valid_n = kWeightShapeN >= kCoveredShapeN || is_full_n_tile || col_offset + row < kWeightShapeN;
        bool valid_k = kWeightShapeK >= kCoveredShapeK || is_full_k_tile || row_offset * ElementQB::kBits / 128 + col < kGlobalRowInt4s;
        bool valid = valid_n && valid_k;
        legacy_load_zfill_pred<kUseCpAsync>(gmem_ptr + row * kGlobalRowInt4s + col,
            smem_addr + swizzled_offset * sizeof(int4), valid, (BlockShape::N * kRowInt4s) % kNumLoadThreads == 0 || row < BlockShape::N);
      } else {
        legacy_load_pred<kUseCpAsync, int4, 0, kEvictWeightsFirst>(gmem_ptr + row * kGlobalRowInt4s + col,
            smem_addr + swizzled_offset * sizeof(int4), row < BlockShape::N);
      }
    }
  }

  CUDA_INLINE
  void load_flat(uint32_t smem_addr) {
    constexpr uint32_t kChunkRows = MIN(64u, BlockShape::N);
    constexpr uint32_t kTileInt4s = kChunkRows * BlockShape::K * ElementQB::kBits / 128;
    constexpr bool kHasAlignedNChunks = BlockShape::N % kChunkRows == 0 && kWeightShapeN % kChunkRows == 0;
    constexpr bool kUseChunkNBounds = kUseCpAsync && kHasAlignedNChunks;
    bool is_full_n_tile = !kUseChunkNBounds && col_offset + BlockShape::N <= kWeightShapeN;
    bool is_full_k_tile = row_offset + BlockShape::K <= kWeightShapeK;
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < CEIL_DIV(kNumInt4s, kNumLoadThreads); ++i) {
      uint32_t index = i * kNumLoadThreads + ctx.load_thread_id();
      uint32_t gmem_row = index / kTileInt4s * 64 + index % kChunkRows;
      uint32_t row = gmem_row;
      uint32_t col = index % kTileInt4s / kChunkRows;
      if constexpr (Ctx::kUseWgmmaCpAsyncNPermute) row = permute_wgmma_ss_row(row);
      uint32_t offset = col * BlockShape::N + row;
      uint32_t gmem_offset = col * kWeightShapeN + gmem_row;
      if constexpr (kNeedsBoundsCheck) {
        bool valid_n;
        bool valid_k;
        if constexpr (kUsePrecomputedFlatBounds) {
          constexpr uint32_t kChunkIters = kFlatTileInt4s / kNumLoadThreads;
          valid_n = kWeightShapeN >= kCoveredShapeN || int32_t(i / kChunkIters * (64 / kFlatChunkRows)) < remaining_n_chunks;
          valid_k = kWeightShapeK >= kCoveredShapeK || int32_t(i % kChunkIters * (kNumLoadThreads / kFlatChunkRows)) < remaining_k_chunks;
        } else {
          if constexpr (kUseChunkNBounds) {
            uint32_t chunk_index;
            if constexpr (kTileInt4s % kNumLoadThreads == 0) chunk_index = i / (kTileInt4s / kNumLoadThreads);
            else chunk_index = index / kTileInt4s;
            valid_n = kWeightShapeN >= kCoveredShapeN || col_offset / kChunkRows + chunk_index * (64 / kChunkRows) < kWeightShapeN / kChunkRows;
          } else {
            valid_n = kWeightShapeN >= kCoveredShapeN || is_full_n_tile || col_offset + gmem_row < kWeightShapeN;
          }
          valid_k = kWeightShapeK >= kCoveredShapeK || is_full_k_tile || row_offset * ElementQB::kBits / 128 + col < kWeightShapeK * ElementQB::kBits / 128;
        }
        bool valid = valid_n && valid_k;
        legacy_load_zfill_pred<kUseCpAsync>(gmem_ptr + gmem_offset, smem_addr + offset * sizeof(int4), valid, kNumInt4s % kNumLoadThreads == 0 || index < kNumInt4s);
      } else {
        legacy_load_pred<kUseCpAsync, int4, 0, kEvictWeightsFirst>(gmem_ptr + gmem_offset, smem_addr + offset * sizeof(int4), index < kNumInt4s);
      }
    }
  }

  CUDA_INLINE
  void load_raw_aiu(uint32_t smem_addr) {
    const uint32_t warp_id = ctx.load_thread_id() / 32;
    uint64_t expert_offset = uint64_t(expert_index) * kWeightShapeN * kWeightShapeK * ElementQB::kBits / 128;
    // AIU pads at descriptor boundaries, so each expert needs its own base and dimensions.
    PRAGMA_UNROLL
    for (uint32_t slab = warp_id; slab < CEIL_DIV(BlockShape::K, kSwizzleK); slab += kNumLoadThreads / 32) {
      aiu_load_gmem<ElementQB::kBits>(
          gmem_ptr_raw + expert_offset, smem_addr + slab * BlockShape::N * kSwizzleBytes,
          kWeightShapeN, kWeightShapeK,
          col_offset, row_offset + slab * kSwizzleK,
          BlockShape::N, kSwizzleK);
    }
  }

  // Copies the slice's part of the 16-bit row list (num_blocks whole K blocks from
  // the seek position, padded) into SMEM with cp.async, at its list positions. The
  // caller commits and waits before calling set_gathered_range.
  CUDA_INLINE
  void load_gathered_rows(uint32_t num_blocks) {
    static_assert(BlockShape::K % 8 == 0);
    const uint32_t first_int4 = gathered_k_block * BlockShape::K / 8;
    const uint32_t num_int4s = num_blocks * BlockShape::K / 8;
    const uint16_t *expert_rows = reinterpret_cast<const uint16_t *>(ctx.params.sorted_ids_ptr) + gathered_expert * ProblemShape::K;
    const int4 *source = reinterpret_cast<const int4 *>(expert_rows) + first_int4;
    int4 *destination = reinterpret_cast<int4 *>(ctx.smem.gk_rows) + first_int4;
    for (uint32_t i = ctx.load_thread_id(); i < num_int4s; i += kNumLoadThreads)
      legacy_load<kUseCpAsync>(source + i, destination + i);
  }

  // Returns the first and last scale groups of the slice's rows. Lists are padded
  // with their last listed row, so padded rows stay in this range and their zero
  // inputs never meet unconverted scales.
  CUDA_INLINE
  uint2 set_gathered_range(uint32_t num_blocks) {
    const uint32_t first = gathered_k_block * BlockShape::K;
    const uint32_t last = first + num_blocks * BlockShape::K - 1;
    return {ctx.smem.gk_rows[first] / Ctx::kWeightScaleGroupSize, ctx.smem.gk_rows[last] / Ctx::kWeightScaleGroupSize};
  }

  static constexpr uint32_t kGatheredRowInt4s = BlockShape::N * ElementQB::kBits / 128;
  static constexpr uint32_t kGatheredLoads = CEIL_DIV(BlockShape::K * kGatheredRowInt4s, kNumLoadThreads);

  // Reads this thread's row indices of the stage at gathered_k_block from the row list.
  // Issued one stage ahead, so the shared-memory latency overlaps the stage before.
  CUDA_INLINE
  void stage_gathered_rows() {
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < kGatheredLoads; ++i) {
      const uint32_t index = i * kNumLoadThreads + ctx.load_thread_id();
      // The row buffer has one spare K block for the read past the last block.
      staged_rows[i] = ctx.smem.gk_rows[gathered_k_block * BlockShape::K + index / kGatheredRowInt4s];
    }
  }

  // Copies this stage's listed K rows into SMEM, row-major: each row holds this
  // tile's BlockN 4-bit values (the row-addressable gathered layout). Also records
  // the byte offset of each row's scale group row in the tile's 16-bit scale block.
  CUDA_INLINE
  void load_gathered(uint32_t stage_id) {
    static_assert(ElementQB::kBits == 4 && kUseCpAsync && !kUseTma);
    constexpr uint32_t kNumRowInt4s = BlockShape::K * kGatheredRowInt4s;
    constexpr uint32_t kGmemRowBytes = ProblemShape::N * ElementQB::kBits / 8;
    using RowOffset = std::conditional_t<(uint64_t(ProblemShape::K) * kGmemRowBytes < (1ull << 32)), uint32_t, uint64_t>;
    const uint32_t smem_addr = ctx.smem_stage_b_addr(stage_id);
    uint32_t *scale_offsets = ctx.smem.stages[stage_id].gk_scale_offsets;
    const uint8_t *expert_base = reinterpret_cast<const uint8_t *>(gmem_ptr_raw) +
                                 uint64_t(gathered_expert) * ProblemShape::K * kGmemRowBytes +
                                 gathered_n_block * (BlockShape::N * ElementQB::kBits / 8);
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < kGatheredLoads; ++i) {
      const uint32_t index = i * kNumLoadThreads + ctx.load_thread_id();
      const bool is_valid = kNumRowInt4s % kNumLoadThreads == 0 || index < kNumRowInt4s;
      const uint32_t row = is_valid ? index / kGatheredRowInt4s : 0;
      const uint32_t col = index % kGatheredRowInt4s;
      const int4 *source = reinterpret_cast<const int4 *>(expert_base + RowOffset(staged_rows[i]) * kGmemRowBytes) + col;
      const uint32_t smem_col = col ^ gathered_chunk_swizzle<kGatheredRowInt4s * 16>(row);
      legacy_load_pred<kUseCpAsync, int4, 0, kEvictWeightsFirst>(
          source, smem_addr + (row * kGatheredRowInt4s + smem_col) * sizeof(int4), is_valid);
      if (is_valid && col == 0) scale_offsets[row] = staged_rows[i] / Ctx::kWeightScaleGroupSize * (BlockShape::N * 2);
    }
  }

  CUDA_INLINE
  void load_legacy(uint32_t smem_addr) {
    if constexpr (kUsePackedBounds) {
      constexpr uint32_t kRowsPerIteration = kNumLoadThreads / kSmemStride;
      uint32_t thread_id = ctx.load_thread_id();
      const int4 *thread_gmem = gmem_ptr + (thread_id / kSmemStride) * kGmemStride + thread_id % kSmemStride;
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < CEIL_DIV(kNumInt4s, kNumLoadThreads); ++i) {
        uint32_t index = i * kNumLoadThreads + thread_id;
        bool valid_k = kWeightShapeK >= kCoveredShapeK || int32_t(i * kRowsPerIteration) < remaining_k_rows;
        legacy_load_zfill_pred<kUseCpAsync>(thread_gmem + i * kRowsPerIteration * kGmemStride,
            smem_addr + index * sizeof(int4), is_valid_n && valid_k, kNumInt4s % kNumLoadThreads == 0 || index < kNumInt4s);
      }
    } else if constexpr (kNeedsBoundsCheck) {
      bool is_full_n_tile = col_offset * kPackSizeK / 4 + kSmemStride <= kGmemStride;
      bool is_full_k_tile = row_offset + BlockShape::K / kPackSizeK <= kWeightShapeK / kPackSizeK;
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < CEIL_DIV(kNumInt4s, kNumLoadThreads); ++i) {
        uint32_t index = i * kNumLoadThreads + ctx.load_thread_id();
        uint32_t row = index / kSmemStride;
        uint32_t col = index % kSmemStride;
        bool valid_n = kWeightShapeN >= kCoveredShapeN || is_full_n_tile || col_offset * kPackSizeK / 4 + col < kGmemStride;
        bool valid_k = kWeightShapeK >= kCoveredShapeK || is_full_k_tile || row_offset + row < kWeightShapeK / kPackSizeK;
        bool valid = valid_n && valid_k;
        legacy_load_zfill_pred<kUseCpAsync>(gmem_ptr + row * kGmemStride + col,
            smem_addr + index * sizeof(int4), valid, kNumInt4s % kNumLoadThreads == 0 || index < kNumInt4s);
      }
    } else {
      legacy_load_2d<kUseCpAsync, kNumInt4s, kNumLoadThreads,
          kGmemStride, kSmemStride, kLoadThreadOffset, int4, kEvictWeightsFirst>(gmem_ptr, smem_addr);
    }
  }

  CUDA_INLINE
  void advance() {
    if constexpr (Ctx::kUseGatheredK) {
      gathered_k_block++;
      stage_gathered_rows();
      return;
    }
    if constexpr (kUsePackedBounds) remaining_k_rows -= int32_t(BlockShape::K / kPackSizeK);
    if constexpr (kUsePrecomputedFlatBounds) remaining_k_chunks -= int32_t(BlockShape::K * ElementQB::kBits / 128);
    if constexpr (Ctx::kUseRawWeight || Ctx::kUseFlatWeight) {
      row_offset += BlockShape::K;
      if constexpr (!kUseTma) gmem_ptr += BlockShape::K * ElementQB::kBits / 128 * (Ctx::kUseFlatWeight ? kWeightShapeN : 1);
      return;
    }
    row_offset += BlockShape::K / kPackSizeK;
    if constexpr (!kUseAiu) gmem_ptr += kGmemStride * BlockShape::K / kPackSizeK;
  }

  CUDA_INLINE
  void seek(uint32_t expert_id, uint32_t n_block_id, uint32_t k_block_id) {
    if constexpr (Ctx::kUseGatheredK) {
      gathered_expert = expert_id;
      gathered_n_block = n_block_id;
      gathered_k_block = k_block_id;
      return;
    }
    expert_index = expert_id;
    if constexpr (Ctx::kUseRawWeight || Ctx::kUseFlatWeight) {
      row_offset = k_block_id * BlockShape::K;
      col_offset = n_block_id * BlockShape::N;
      if constexpr (kUsePrecomputedFlatBounds) {
        remaining_n_chunks = int32_t(kWeightShapeN / kFlatChunkRows) - int32_t(col_offset / kFlatChunkRows);
        uint32_t thread_column = ctx.load_thread_id() / kFlatChunkRows;
        remaining_k_chunks = int32_t(kWeightShapeK * ElementQB::kBits / 128) - int32_t(row_offset * ElementQB::kBits / 128 + thread_column);
      }
      if constexpr (!kUseTma) {
        if constexpr (Ctx::kUseFlatWeight) {
          uint64_t expert_offset = uint64_t(expert_id) * kWeightShapeN * kWeightShapeK;
          uint64_t offset = expert_offset + uint64_t(row_offset) * kWeightShapeN;
          gmem_ptr = gmem_ptr_raw + offset * ElementQB::kBits / 128 + n_block_id * BlockShape::N;
        } else {
          uint64_t offset = (uint64_t(expert_id) * kWeightShapeN + col_offset) * kWeightShapeK + row_offset;
          gmem_ptr = gmem_ptr_raw + offset * ElementQB::kBits / 128;
        }
      }
      return;
    }
    row_offset = k_block_id * (BlockShape::K / kPackSizeK);
    col_offset = n_block_id * BlockShape::N * ElementQB::kBits / 32;
    if constexpr (kUsePackedBounds) {
      uint32_t thread_id = ctx.load_thread_id();
      is_valid_n = kWeightShapeN >= kCoveredShapeN || n_block_id * kSmemStride + thread_id % kSmemStride < kGmemStride;
      remaining_k_rows = int32_t(kWeightShapeK / kPackSizeK) - int32_t(row_offset + thread_id / kSmemStride);
    }

    uint64_t gmem_offset = expert_id * kGmemExpertStride;
    if constexpr (!kUseAiu) gmem_offset += n_block_id * kSmemStride + k_block_id * (kGmemStride * BlockShape::K / kPackSizeK);
    gmem_ptr = gmem_ptr_raw + gmem_offset;
  }
};
