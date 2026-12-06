#pragma once

#include <humming/utils/all.cuh>


template <class Ctx>
class S2RMemoryLoaderBZP {
private:
  using BlockShape = typename Ctx::BlockShape;
  using WarpShape = typename Ctx::WarpShape;
  using ElementA = typename Ctx::ElementA;
  using ElementQB = typename Ctx::ElementQB;

  static constexpr bool kIsFpZeroPoint = Ctx::kIsFpZeroPoint;
  static constexpr bool kIsChannelScale = Ctx::kIsChannelWeightScale;
  static constexpr bool kIsGroupScale = Ctx::kIsGroupWeightScale;
  static constexpr uint32_t kGroupSize = kIsChannelScale ? BlockShape::K : Ctx::kWeightScaleGroupSize;

  static constexpr uint32_t kPartMmaShapeK = Ctx::kPartMmaShapeK;
  static constexpr uint32_t M_WARPS = Ctx::M_WARPS;
  static constexpr uint32_t N_WARPS = Ctx::N_WARPS;
  static constexpr uint32_t K_WARPS = Ctx::K_WARPS;

  static constexpr uint32_t kNumZPBits = kIsFpZeroPoint ? 16 : MAX(4, static_next_power_of_2(ElementQB::kBits));
  static constexpr uint32_t kNumGroupsPerMma = Ctx::kUseBlockScaledMma && ElementA::kBits == 4 && kIsGroupScale ? kPartMmaShapeK / kGroupSize : 1;
  static constexpr uint32_t kLoadBytes = WarpShape::N / 8 * kNumZPBits / 8 * kNumGroupsPerMma;
  using LoadType = typename LoadTypeChooser<kLoadBytes>::Type;
  static constexpr uint32_t kSmemStride = BlockShape::N * kNumZPBits / 32 / 4 * kNumGroupsPerMma;
  static constexpr uint32_t kSmemStrideLoadType = kSmemStride * 16 / sizeof(LoadType);

  using StageStorage = typename Ctx::SharedStorage::StageStorage;
  static constexpr uint32_t kStageStride = sizeof(StageStorage);

  Ctx &ctx;
  uint32_t stage0_bzp_addr = 0;

public:
  CUDA_INLINE S2RMemoryLoaderBZP(Ctx &ctx) : ctx(ctx) {
    if constexpr (Ctx::kHasZeroPoint) {
      if constexpr (kIsChannelScale) {
        stage0_bzp_addr = cast_smem_ptr_to_uint(ctx.smem.bzp_c);
      } else {
        stage0_bzp_addr = cast_smem_ptr_to_uint(ctx.smem.stages[0].bzp);
      }
    }
  }

  CUDA_INLINE
  void load(uint32_t stage_id, uint32_t *regs_ptr, int32_t iter_id) {
    static_assert(BlockShape::N >= 64);
    const uint32_t smem_addr = kIsChannelScale ? stage0_bzp_addr : (stage0_bzp_addr + stage_id * kStageStride);
    constexpr uint32_t kNumWarpsEvery64Rows = 64 / WarpShape::N;
    uint32_t warp_id = ctx.warp_id();
    uint32_t lane_id = ctx.lane_id();

    if constexpr (!kIsFpZeroPoint) {
      uint32_t zp_sh_rd = ctx.n_warp_id() / kNumWarpsEvery64Rows * (8 * kNumWarpsEvery64Rows);
      zp_sh_rd += lane_id / 4 * kNumWarpsEvery64Rows + warp_id % kNumWarpsEvery64Rows;

      if constexpr (kGroupSize < BlockShape::K) {
        uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
        uint32_t row_index;
        if constexpr (kNumGroupsPerMma > 1) row_index = k_index / kPartMmaShapeK;
        else row_index = k_index / kGroupSize;
        zp_sh_rd += row_index * kSmemStrideLoadType;
      };

      LoadType *reg_ptr_load = reinterpret_cast<LoadType *>(regs_ptr);
      LoadType val = ld_shared_val<LoadType>(smem_addr + zp_sh_rd * sizeof(LoadType));

      if constexpr (sizeof(LoadType) < sizeof(uint32_t)) {
        regs_ptr[0] = static_cast<uint32_t>(val);
      } else {
        reg_ptr_load[0] = val;
      }
    } else {
      static_assert(ElementA::kBits == 16);
      uint32_t zp_sh_rd = lane_id / 4 + (ctx.n_warp_id() / (64 / WarpShape::N)) * 8;
      if (WarpShape::N == 32) zp_sh_rd = zp_sh_rd * 2 + warp_id % 2;
      if constexpr (kGroupSize < BlockShape::K) {
        uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
        uint32_t group_index = k_index / kGroupSize;
        zp_sh_rd += group_index * kSmemStrideLoadType;
      };
      LoadType *reg_ptr_load = reinterpret_cast<LoadType *>(regs_ptr);
      reg_ptr_load[0] = ld_shared_val<LoadType>(smem_addr + zp_sh_rd * sizeof(LoadType));
    }
  }
};
