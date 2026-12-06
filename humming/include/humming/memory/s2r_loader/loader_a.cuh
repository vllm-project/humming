#pragma once

#include <humming/utils/all.cuh>


template <class Ctx>
class S2RMemoryLoaderA {
private:
  using MmaOpClass = typename Ctx::MmaOpClass;
  using MmaShape = typename Ctx::MmaShape;
  using SharedStorage = typename Ctx::SharedStorage;
  using BlockShape = typename Ctx::BlockShape;
  using WarpShape = typename Ctx::WarpShape;
  using ElementA = typename Ctx::ElementA;

  using StageStorage = typename SharedStorage::StageStorage;
  static constexpr uint32_t kStageStride = sizeof(StageStorage);

  Ctx &ctx;
  uint32_t stage0_a_addr;

public:
  CUDA_INLINE S2RMemoryLoaderA(Ctx &ctx)
      : ctx(ctx), stage0_a_addr(cast_smem_ptr_to_uint(ctx.smem.stages[0].a)) {}

  CUDA_INLINE
  void load(uint32_t stage_id, uint32_t *regs_ptr, uint32_t iter_id) {
    if constexpr (USE_PPU && !Ctx::kIsIndexedGemm && Ctx::kUseCpAsync && !Ctx::kUseTmaA)
      return load_aiu(stage_id, regs_ptr, iter_id);
    const uint32_t lane_id = ctx.lane_id();
    const uint32_t k_warp_id = ctx.k_warp_id();
    const uint32_t stage_addr = stage0_a_addr + stage_id * kStageStride;
    uint32_t smem_uint = offsetof(SharedStorage, stages) + stage_id * kStageStride;
    uint32_t smem_base = smem_uint / 128 % (BlockShape::K * ElementA::kBits == 512 ? 4 : 8);

    PRAGMA_UNROLL
    for (uint32_t load_iter_id = 0; load_iter_id < CEIL_DIV(WarpShape::M, 16); load_iter_id++) {

      uint32_t row = ctx.m_warp_offset() + load_iter_id * 16;
      uint32_t col = iter_id * 2 + k_warp_id * (Ctx::kWarpIters * 2);

      if constexpr (MmaShape::M == 8 || USE_PPU) {
        row += (lane_id / 16) * 8 + lane_id % 8;
        col += (lane_id / 8) % 2;
      } else {
        row += lane_id % 16;
        col += lane_id / 16;
      }

      if constexpr (BlockShape::K * ElementA::kBits > 1024) {
        row = BlockShape::M * (col / 8) + row;
        col = (col % 8) ^ ((row + smem_base) % 8);
      } else if constexpr (BlockShape::K * ElementA::kBits == 1024) {
        col = col ^ ((row + smem_base) % 8);
      } else if constexpr (BlockShape::K * ElementA::kBits == 512) {
        col = row % 2 * 4 + col;
        row = row / 2;
        col = col ^ ((row + smem_base) % 4);
      }

      uint32_t a_sh_rd = row * 8 + col;

      if ((load_iter_id == CEIL_DIV(WarpShape::M, 16) - 1) && WarpShape::M % 16 == 8) {
        ld_shared<2>(stage_addr + a_sh_rd * sizeof(int4), reinterpret_cast<int4 *>(regs_ptr) + load_iter_id);
      } else {
        ld_shared<4>(stage_addr + a_sh_rd * sizeof(int4), reinterpret_cast<int4 *>(regs_ptr) + load_iter_id);
      }
    };
  };

  CUDA_INLINE
  void load_aiu(uint32_t stage_id, uint32_t *regs_ptr, uint32_t iter_id) {
    const uint32_t k_warp_id = ctx.k_warp_id();
    uint32_t col = iter_id * 2 + k_warp_id * (Ctx::kWarpIters * 2);
    uint32_t subblock_id = col / 8;
    col = col % 8;

    uint32_t row = ctx.m_warp_offset();
    const uint32_t smem_addr_new =
        stage0_a_addr + stage_id * kStageStride + subblock_id * (BlockShape::M * 1024 / 128) * sizeof(int4);

    PRAGMA_UNROLL
    for (uint32_t load_iter_id = 0; load_iter_id < CEIL_DIV(WarpShape::M, 16); load_iter_id++) {
      aiu_ld_shared<4>(
          smem_addr_new, regs_ptr + load_iter_id * 4,
          BlockShape::M,
          row, col * 16);
      row += 16;
    }
  }
};
