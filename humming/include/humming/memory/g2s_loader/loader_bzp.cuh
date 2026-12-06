#pragma once

#include <humming/utils/all.cuh>


template <class Ctx>
class G2SMemoryLoaderBZP {
private:
  using ProblemShape = typename Ctx::ProblemShape;
  using BlockShape = typename Ctx::BlockShape;
  using ElementA = typename Ctx::ElementA;
  using ElementQB = typename Ctx::ElementQB;

  static constexpr bool kUseWarpSpec = Ctx::kUseWarpSpec;
  static constexpr bool kUseTma = Ctx::kUseTmaBZP;
  static constexpr bool kUseCpAsync = Ctx::kUseCpAsync;
  static constexpr uint32_t kNumLoadThreads = Ctx::kNumLoadThreads;
  static constexpr uint32_t kLoadThreadOffset = Ctx::kLoadThreadOffset;

  static constexpr bool kIsFpZeroPoint = Ctx::kIsFpZeroPoint;
  static constexpr bool kIsChannel = Ctx::kIsChannelWeightScale;
  static constexpr bool kIsGroup = Ctx::kIsGroupWeightScale;
  static constexpr bool kEvictWeightsFirst = Ctx::kUseUmma && Ctx::kIsDenseGemm && kIsGroup && Ctx::kRasterGroupM > 1;
  static constexpr uint32_t kGroupSize = kIsGroup ? Ctx::kWeightScaleGroupSize : ProblemShape::K;

  static constexpr uint32_t kPartMmaShapeK = Ctx::kPartMmaShapeK;
  static constexpr uint32_t kNumGroupsPerMma = Ctx::kUseBlockScaledMma && ElementA::kBits == 4 && kIsGroup ? kPartMmaShapeK / kGroupSize : 1;
  static constexpr uint32_t kNumZPBits = kIsFpZeroPoint ? 16 : MAX(4, static_next_power_of_2(ElementQB::kBits));
  static constexpr uint32_t kSmemStride = BlockShape::N * kNumZPBits / 32 / 4 * kNumGroupsPerMma;
  static constexpr uint32_t kGmemStride = ProblemShape::N * kNumZPBits / 32 / 4 * kNumGroupsPerMma;
  static constexpr uint32_t kProblemNumRows = CEIL_DIV(ProblemShape::K, kGroupSize) / kNumGroupsPerMma;
  static constexpr uint32_t kGmemExpertStride = kGmemStride * kProblemNumRows;
  static constexpr uint32_t kNumRows = kIsChannel ? 1 : CEIL_DIV(BlockShape::K, kGroupSize) / kNumGroupsPerMma;
  static constexpr uint32_t kNumInt4s = kSmemStride * kNumRows;
  static constexpr uint32_t kLoadsPerGroup = kIsChannel ? 1 : CEIL_DIV(kGroupSize, BlockShape::K);

public:
  Ctx &ctx;
  const CUtensorMap *tensor_map_ptr;
  const int4 *gmem_ptr_raw;
  const int4 *gmem_ptr;

  uint32_t row_offset;
  uint32_t expert_index;
  using StageStorage = typename Ctx::SharedStorage::StageStorage;
  static constexpr uint32_t kStageStride = sizeof(StageStorage);

  uint32_t stage0_bzp_addr = 0;
  uint32_t column_offset;
  uint32_t col_offset;
  uint32_t counter = 0;

  CUDA_INLINE
  G2SMemoryLoaderBZP(Ctx &ctx) : ctx(ctx) {
    const void *ptr = ctx.params.bzp;
    if constexpr (kUseTma) {
      tensor_map_ptr = reinterpret_cast<const CUtensorMap *>(ptr);
    } else {
      gmem_ptr_raw = reinterpret_cast<const int4 *>(ptr);
    }
    if constexpr (Ctx::kHasZeroPoint) {
      if constexpr (Ctx::kIsChannelWeightScale) {
        stage0_bzp_addr = cast_smem_ptr_to_uint(ctx.smem.bzp_c);
      } else {
        stage0_bzp_addr = cast_smem_ptr_to_uint(ctx.smem.stages[0].bzp);
      }
    }
  }

  template <bool kShouldAdvance = true>
  CUDA_INLINE void load(uint32_t stage_id, void *mbar_ptr) {
    const uint32_t smem_addr =
        Ctx::kIsChannelWeightScale ? stage0_bzp_addr : (stage0_bzp_addr + stage_id * kStageStride);
    counter = kLoadsPerGroup != 1 ? (counter + 1) % kLoadsPerGroup : 0;
    if constexpr (kUseTma) load_tma(smem_addr, mbar_ptr);
    else load_legacy(smem_addr);
    if constexpr (kShouldAdvance) advance();
  }

  CUDA_INLINE
  void load_tma(uint32_t smem_addr, void *mbar_ptr) {
    if (ctx.load_thread_id() == 0) tma_load_3d<1, kEvictWeightsFirst>(tensor_map_ptr, smem_addr, mbar_ptr, col_offset, row_offset - expert_index * kProblemNumRows, expert_index);
  }

  CUDA_INLINE
  void prefetch_tma() {
    if constexpr (kUseTma) {
      if (ctx.load_thread_id() == 0) tma_prefetch_3d<kEvictWeightsFirst>(tensor_map_ptr, col_offset, row_offset - expert_index * kProblemNumRows, expert_index);
    }
  }

  CUDA_INLINE void load_legacy(uint32_t smem_addr) {
    if constexpr (ProblemShape::N % BlockShape::N == 0 && ProblemShape::K % BlockShape::K == 0) {
      legacy_load_2d<kUseCpAsync, kNumInt4s, kNumLoadThreads, kGmemStride, kSmemStride, kLoadThreadOffset>(gmem_ptr, smem_addr);
    } else {
      legacy_load_2d_zfill<kUseCpAsync, kNumInt4s, kNumLoadThreads, kGmemStride, kSmemStride, kLoadThreadOffset>(
          gmem_ptr, smem_addr, row_offset - expert_index * kProblemNumRows, column_offset, kProblemNumRows, kGmemStride);
    }
  }

  CUDA_INLINE
  void advance() {
    if (kIsGroup && (kLoadsPerGroup == 1 || counter == 0)) {
      row_offset += kNumRows;
      gmem_ptr += kGmemStride * kNumRows;
    }
  };

  CUDA_INLINE
  void seek(uint32_t expert_id, uint32_t n_block_id, uint32_t k_block_id) {
    counter = k_block_id % kLoadsPerGroup;
    expert_index = expert_id;
    column_offset = n_block_id * kSmemStride;
    row_offset = kProblemNumRows * expert_id;
    col_offset = n_block_id * (kIsFpZeroPoint ? BlockShape::N : (BlockShape::N * kNumZPBits / 32 * kNumGroupsPerMma));

    if constexpr (kIsGroup) {
      if constexpr (BlockShape::K >= kGroupSize) {
        row_offset += k_block_id * kNumRows;
      } else {
        row_offset += (k_block_id * BlockShape::K) / kGroupSize / kNumGroupsPerMma;
      }
    }

    uint32_t gmem_offset = row_offset * kGmemStride + n_block_id * kSmemStride;
    gmem_ptr = gmem_ptr_raw + gmem_offset;
  };
};
