#pragma once

#include <humming/utils/all.cuh>


template <class Ctx, bool kSecondary = false>
class S2RMemoryLoaderAS {
private:
  using MmaOpClass = typename Ctx::MmaOpClass;
  using BlockShape = typename Ctx::BlockShape;
  using WarpShape = typename Ctx::WarpShape;
  using ElementA = typename Ctx::ElementA;

  static constexpr bool kUseWgmma = Ctx::kUseWgmma;
  static constexpr bool kUseMxmma = Ctx::kUseMxmma;
  static constexpr bool kIsGroupedGemm = Ctx::kIsGroupedGemm;
  static constexpr bool kConfiguredInputScale = kSecondary ? Ctx::kHasInputScale2 : Ctx::kHasInputScale;
  static constexpr bool kIsTensorScale = kSecondary ? Ctx::kIsTensorInputScale2 : Ctx::kIsTensorInputScale;
  static constexpr bool kHasInputScale = kConfiguredInputScale && !kIsTensorScale;
  static constexpr bool kIsChannelScale = kHasInputScale && (kSecondary || !Ctx::kIsGroupInputScale);
  static constexpr bool kIsGroupScale = kHasInputScale && !kSecondary && Ctx::kIsGroupInputScale;
  static constexpr bool kMMajorInputScale = Ctx::kUseMMajorInputScale && kIsGroupScale;

  static constexpr uint32_t kGroupSize = kIsGroupScale ? Ctx::kInputScaleGroupSize : BlockShape::K;
  static constexpr uint32_t kPartMmaShapeK = Ctx::kPartMmaShapeK;
  static constexpr uint32_t kNumLinesPerBlock = kUseWgmma && kIsGroupScale ? 2 : 1;
  static constexpr uint32_t kSmemStride = CEIL_DIV(BlockShape::K / (kUseMxmma ? 4 : 1), kGroupSize);
  static constexpr uint32_t kScaleBlockM = BlockShape::M + (kIsGroupedGemm ? 4 : 0);

  using StageStorage = typename Ctx::SharedStorage::StageStorage;
  static constexpr uint32_t kStageStride = sizeof(StageStorage);

  Ctx &ctx;
  uint32_t stage0_as_addr = 0;
  uint32_t m_base = 0;

public:
  CUDA_INLINE S2RMemoryLoaderAS(Ctx &ctx) : ctx(ctx) {
    if constexpr (kIsGroupScale) {
      stage0_as_addr = cast_smem_ptr_to_uint(ctx.smem.stages[0].as);
    }
  }

  CUDA_INLINE
  void seek(uint32_t m_offset) {
    m_base = ctx.m_warp_offset();
    if constexpr (kIsGroupedGemm && (kMMajorInputScale || kIsChannelScale)) {
      m_base += m_offset % 4;
    }
  }

  CUDA_INLINE
  void load_sf(uint32_t stage_id, uint32_t *regs_ptr, int32_t iter_id) {
    const uint32_t stage_addr = stage0_as_addr + stage_id * kStageStride;
    uint32_t lane_id = threadIdx.x % 32;

    uint32_t k_warp_base = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
    uint32_t word_base = k_warp_base / kGroupSize / 4;
    uint32_t base = word_base * kScaleBlockM + m_base;

    constexpr uint32_t kNumLoadsPart2 = WarpShape::M % 32 == 0 ? 0 : 1;
    constexpr uint32_t kNumLoadsPart1 = (WarpShape::M - kNumLoadsPart2 * 16) / 32;

    PRAGMA_UNROLL
    for (uint32_t m = 0; m < kNumLoadsPart1; m++) {
      uint32_t m_index = lane_id / 4 + lane_id % 4 * 8 + 32 * m;
      regs_ptr[m] = ld_shared_val<uint32_t>(stage_addr + (base + m_index) * sizeof(uint32_t));
    }

    if constexpr (kNumLoadsPart2 == 1) {
      uint32_t m_index = lane_id / 4 + lane_id % 2 * 8 + kNumLoadsPart1 * 32;
      regs_ptr[kNumLoadsPart1] = ld_shared_val<uint32_t>(stage_addr + (base + m_index) * sizeof(uint32_t));
    }
  }

  CUDA_INLINE
  void load_at(uint32_t smem_addr, uint32_t *regs_ptr, int32_t iter_id) {
    uint32_t lane_id = ctx.lane_id();
    uint32_t sub_row;

    if constexpr (kUseWgmma && kIsChannelScale) {
      sub_row = (lane_id % 4) * 2 + (lane_id % 8) / 4;
    } else if constexpr (kUseWgmma && kIsGroupScale) {
      sub_row = (lane_id % 4) * 2;
    } else if constexpr (!kUseWgmma) {
      sub_row = lane_id / 4;
    }

    uint32_t group_index = 0;
    if constexpr (kGroupSize < BlockShape::K) {
      uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
      group_index = k_index / kGroupSize;
    };

    PRAGMA_UNROLL
    for (uint32_t i = 0; i < WarpShape::M / 8; i++) {
      PRAGMA_UNROLL
      for (uint32_t j = 0; j < kNumLinesPerBlock; j++) {
        uint32_t m_index = m_base + i * 8 + sub_row + j;
        uint32_t smem_idx;
        if constexpr (kMMajorInputScale) {
          smem_idx = group_index * kScaleBlockM + m_index;
        } else if constexpr (kIsChannelScale) {
          smem_idx = m_index;
        } else {
          smem_idx = m_index * kSmemStride + group_index;
        }
        uint32_t reg_idx = i * kNumLinesPerBlock + j;
        regs_ptr[reg_idx] = ld_shared_val<uint32_t>(smem_addr + smem_idx * sizeof(uint32_t));
      }
    }
  }

  CUDA_INLINE
  void load(uint32_t stage_id, uint32_t *regs_ptr, int32_t iter_id) {
    load_at(stage0_as_addr + stage_id * kStageStride, regs_ptr, iter_id);
  }

  CUDA_INLINE
  void load_channel(uint32_t *regs_ptr) {
    if constexpr (kIsChannelScale) {
      load_at(cast_smem_ptr_to_uint(ctx.smem.as_c), regs_ptr, -1);
    }
  }
};
