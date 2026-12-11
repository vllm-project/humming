#pragma once

#include <humming/utils/all.cuh>


template <class Ctx>
class S2RMemoryLoaderBS {
private:
  using BlockShape = typename Ctx::BlockShape;
  using WarpShape = typename Ctx::WarpShape;
  using ElementA = typename Ctx::ElementA;
  using ElementBS = typename Ctx::ElementBS;

  static constexpr bool kUseWgmma = Ctx::kUseWgmma;
  static constexpr bool kUseMxmma = Ctx::kUseMxmma;
  static constexpr bool kIsChannel = Ctx::kIsChannelWeightScale;
  static constexpr bool kIsBlock = Ctx::kIsBlockWeightScale;
  static constexpr bool kUseFusedE8m0Scale = Ctx::kUseFusedE8m0Scale;
  static constexpr uint32_t kGroupSize = Ctx::kWeightScaleGroupSize > 0 ? Ctx::kWeightScaleGroupSize : BlockShape::K;
  static constexpr uint32_t kGroupSizeN = Ctx::kWeightScaleGroupSizeN;
  static constexpr uint32_t kPartMmaShapeK = Ctx::kPartMmaShapeK;
  static constexpr uint32_t M_WARPS = Ctx::M_WARPS;
  static constexpr uint32_t N_WARPS = Ctx::N_WARPS;
  static constexpr uint32_t kSmemStride = BlockShape::N * ElementBS::kBits / 32 / 4;
  static constexpr uint32_t kScaleVec = kPartMmaShapeK / kGroupSize;
  static constexpr uint32_t kWarpIters = Ctx::kWarpIters;
  static constexpr uint32_t kGatheredHoistedIters = 2;
  static constexpr bool kGatheredPairAligned = Ctx::kUseGatheredPairAligned;

  static constexpr bool kHasDynamicWarpGroup = Ctx::kUseUmma && N_WARPS > 4;
  static constexpr bool kHasStageBS =
      Ctx::kWeightScaleGroupSize > 0 && (Ctx::kIsGroupWeightScale || Ctx::kIsBlockWeightScale);
  static constexpr bool kUsesPlainStageLayout =
      kHasStageBS && !kHasDynamicWarpGroup && !kUseMxmma && !Ctx::kUseWgmmaSsNLayout &&
      !(Ctx::kUsePackedKLayout && kUseFusedE8m0Scale) && !kIsBlock && !Ctx::kUseMmaGroupScaleLayout1;
  static constexpr bool kUseCachedLayout2 =
      kUsesPlainStageLayout && !kUseFusedE8m0Scale && !kIsChannel && !kUseWgmma && ElementA::kBits != 16;
  static constexpr bool kUseCachedLayout1 = kUsesPlainStageLayout && !kUseCachedLayout2;

  Ctx &ctx;
  uint32_t stage0_bs_addr = 0;
  // Gathered K: the lane's per-row scale offsets of its second K16 step of the
  // current stage, fetched together with the first step's (see load_gathered).
  uint32_t next_row_offsets[4];

public:
  CUDA_INLINE S2RMemoryLoaderBS(Ctx &ctx) : ctx(ctx) {
    if constexpr (kUseCachedLayout1) {
      uint32_t base_addr = ctx.smem_stage_bs_addr(0);
      using LoadType = typename LoadTypeChooser<WarpShape::N / 8 * ElementBS::kBits / 8>::Type;
      constexpr uint32_t kNumWarpsPerPackBlock = 64 / WarpShape::N;
      constexpr uint32_t kPackBlockSize = 64 * ElementBS::kBits / 8 / sizeof(LoadType);
      uint32_t lane_id = ctx.lane_id();
      uint32_t n_warp_id = ctx.n_warp_id();
      uint32_t pack_block_id = n_warp_id / kNumWarpsPerPackBlock;
      uint32_t s_sh_rd = (lane_id / 4) * kNumWarpsPerPackBlock + n_warp_id % kNumWarpsPerPackBlock +
                         pack_block_id * kPackBlockSize;
      stage0_bs_addr = base_addr + s_sh_rd * sizeof(LoadType);
    } else if constexpr (kUseCachedLayout2) {
      uint32_t base_addr = ctx.smem_stage_bs_addr(0);
      using LoadType = typename LoadTypeChooser<MIN(WarpShape::N, 32) / 4 * ElementBS::kBits / 8>::Type;
      constexpr uint32_t kNumWarpsPerPackBlock = 32 / MIN(WarpShape::N, 32);
      constexpr uint32_t kPackBlockSize = 32 * ElementBS::kBits / 8 / sizeof(LoadType);
      uint32_t lane_id = ctx.lane_id();
      uint32_t n_warp_id = ctx.n_warp_id();
      uint32_t pack_block_id = n_warp_id / kNumWarpsPerPackBlock;
      uint32_t s_sh_rd = (lane_id % 4) * kNumWarpsPerPackBlock + n_warp_id % kNumWarpsPerPackBlock +
                         pack_block_id * kPackBlockSize * CEIL_DIV(WarpShape::N, 32);
      stage0_bs_addr = base_addr + s_sh_rd * sizeof(LoadType);
    }
  }

  CUDA_INLINE
  void load_sf(uint32_t stage_id, uint32_t *regs_ptr, int32_t iter_id) {
    const uint32_t stage_addr = ctx.smem_stage_bs_addr(stage_id);
    uint32_t warp_id = ctx.warp_id();
    uint32_t lane_id = threadIdx.x % 32;

    uint32_t k_warp_base = (warp_id / (M_WARPS * N_WARPS)) * WarpShape::K + iter_id * kPartMmaShapeK;
    uint32_t group_base = k_warp_base / kGroupSize / (kScaleVec == 1 ? 2 : 4);

    if constexpr (kScaleVec == 1 && WarpShape::N == 16) {
      uint32_t s_sh_rd = lane_id / 4;
      uint32_t idx = group_base * (BlockShape::N / 2) + (warp_id % N_WARPS) * (WarpShape::N / 2) + s_sh_rd;
      regs_ptr[0] = ld_shared_val<uint32_t>(stage_addr + idx * sizeof(uint32_t));
    } else if constexpr (WarpShape::N == 32 && kScaleVec == 1) {
      uint32_t s_sh_rd = (lane_id % 2) * 8 + lane_id / 4;
      uint32_t idx = group_base * (BlockShape::N / 2) + (warp_id % N_WARPS) * (WarpShape::N / 2) + s_sh_rd;
      regs_ptr[0] = ld_shared_val<uint32_t>(stage_addr + idx * sizeof(uint32_t));
    } else if constexpr (WarpShape::N == 16) {
      uint32_t n_warp_id = warp_id % N_WARPS;
      uint32_t s_sh_rd = ((lane_id % 4) ^ ((n_warp_id % 2) * 2)) * 8 + lane_id / 4;
      uint32_t n_warp_group_base = n_warp_id / 2 * 32;
      uint32_t idx = group_base * BlockShape::N + n_warp_group_base + s_sh_rd;
      regs_ptr[0] = ld_shared_val<uint32_t>(stage_addr + idx * sizeof(uint32_t));
    } else {
      uint32_t s_sh_rd = lane_id % 4 * 8 + lane_id / 4;
      constexpr uint32_t kRowStride = kScaleVec == 1 ? BlockShape::N / 2 : BlockShape::N;
      uint32_t nb = (warp_id % N_WARPS) * (kScaleVec == 1 ? WarpShape::N / 2 : WarpShape::N);
      uint32_t base_addr = stage_addr + (group_base * kRowStride + nb + s_sh_rd) * sizeof(uint32_t);

      PRAGMA_UNROLL
      for (uint32_t i = 0; i < WarpShape::N / (kScaleVec == 1 ? 64 : 32); i++) {
        regs_ptr[i] = ld_shared_val<uint32_t>(base_addr + i * 32 * sizeof(uint32_t));
      }
    }
  }

  // Gathered K: each of the lane's K rows (2t, 2t+1, 2t+8, 2t+9 of the K16 step)
  // carries its own group scales. Loads, from the tile's dequantized scale block,
  // the lane's eight 16-bit N scales (n = g + 8m of the warp's N64 chunk) of each
  // row's group, addressed by the stage's per-row scale offsets (always valid:
  // written from listed rows, or zeroed at kernel start).
  CUDA_INLINE
  void load_gathered(const uint32_t *scale_offsets, const int4 *tile_dq_scales, uint32_t *regs_ptr, uint32_t iter_id) {
    static_assert(WarpShape::N == 64);
    const uint32_t lane_id = ctx.lane_id();
    const uint32_t row = ctx.k_warp_offset() + iter_id * 16 + lane_id % 4 * 2;
    const uint32_t col = ctx.n_warp_offset() + lane_id / 4 * 8;
    const uint8_t *lane_scales = reinterpret_cast<const uint8_t *>(tile_dq_scales) + col * 2;
    uint4 *destination = reinterpret_cast<uint4 *>(regs_ptr);
    if constexpr (kWarpIters == kGatheredHoistedIters) {
      // The warp's K32 range is fixed by k_warp_offset, so both K16 steps' offset
      // pairs are fetched with the stage's first step; only that step waits on the
      // offset load, the second addresses the tile from registers.
      uint32_t row_offsets[4];
      if (iter_id == 0) {
        const uint2 low0 = *reinterpret_cast<const uint2 *>(scale_offsets + row);
        const uint2 high0 = *reinterpret_cast<const uint2 *>(scale_offsets + row + 8);
        const uint2 low1 = *reinterpret_cast<const uint2 *>(scale_offsets + row + 16);
        const uint2 high1 = *reinterpret_cast<const uint2 *>(scale_offsets + row + 24);
        row_offsets[0] = low0.x;
        row_offsets[1] = low0.y;
        row_offsets[2] = high0.x;
        row_offsets[3] = high0.y;
        next_row_offsets[0] = low1.x;
        next_row_offsets[1] = low1.y;
        next_row_offsets[2] = high1.x;
        next_row_offsets[3] = high1.y;
      } else {
        PRAGMA_UNROLL
        for (uint32_t i = 0; i < 4; i++) {
          row_offsets[i] = next_row_offsets[i];
        }
      }
      // Pair-aligned row lists: rows 2t + 1 and 2t + 9 share the scales of 2t and 2t + 8.
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < 4; i += kGatheredPairAligned ? 2 : 1) {
        destination[i] = *reinterpret_cast<const uint4 *>(lane_scales + row_offsets[i]);
      }
      return;
    }
    // Rows (2t, 2t + 1) and (2t + 8, 2t + 9) are adjacent pairs of offsets.
    const uint2 low_pair = *reinterpret_cast<const uint2 *>(scale_offsets + row);
    const uint2 high_pair = *reinterpret_cast<const uint2 *>(scale_offsets + row + 8);
    const uint32_t row_offsets[4] = {low_pair.x, low_pair.y, high_pair.x, high_pair.y};
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < 4; i++)
      destination[i] = *reinterpret_cast<const uint4 *>(lane_scales + row_offsets[i]);
  }

  CUDA_INLINE
  void load(uint32_t stage_id, uint32_t *regs_ptr, int32_t iter_id) {
    if constexpr (kUseCachedLayout1) {
      using LoadType = typename LoadTypeChooser<WarpShape::N / 8 * ElementBS::kBits / 8>::Type;
      uint32_t group_byte_offset = 0;
      if constexpr (kGroupSize < BlockShape::K) {
        uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
        group_byte_offset = (k_index / kGroupSize) * (kSmemStride * 16);
      }
      const uint32_t addr = stage0_bs_addr + stage_id * Ctx::kStageStride + group_byte_offset;
      reinterpret_cast<LoadType *>(regs_ptr)[0] = ld_shared_val<LoadType>(addr);
    } else if constexpr (kUseCachedLayout2) {
      using LoadType = typename LoadTypeChooser<MIN(WarpShape::N, 32) / 4 * ElementBS::kBits / 8>::Type;
      constexpr uint32_t kPackBlockSize = 32 * ElementBS::kBits / 8 / sizeof(LoadType);
      uint32_t group_byte_offset = 0;
      if constexpr (kGroupSize < BlockShape::K) {
        uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
        group_byte_offset = (k_index / kGroupSize) * (kSmemStride * 16);
      }
      const uint32_t addr = stage0_bs_addr + stage_id * Ctx::kStageStride + group_byte_offset;
      LoadType *dst = reinterpret_cast<LoadType *>(regs_ptr);
      PRAGMA_UNROLL
      for (uint32_t j = 0; j < CEIL_DIV(WarpShape::N, 32); j++) {
        dst[j] = ld_shared_val<LoadType>(addr + kPackBlockSize * j * sizeof(LoadType));
      }
    } else {
      load_at(ctx.smem_stage_bs_addr(stage_id), regs_ptr, iter_id);
    }
  }

  CUDA_INLINE
  void load_channel(uint32_t *regs_ptr) {
    if constexpr (kIsChannel) {
      load_at(ctx.smem_channel_bs_addr(), regs_ptr, -1);
    }
  }

  CUDA_INLINE
  void load_at(uint32_t smem_addr, uint32_t *regs_ptr, int32_t iter_id) {
    if constexpr (Ctx::kUseWgmmaSsNLayout && !kIsBlock) {
      load_wgmma_ss(smem_addr, regs_ptr, iter_id);
    } else if constexpr (Ctx::kUsePackedKLayout && kUseFusedE8m0Scale) {
      load_packed_k(smem_addr, regs_ptr, iter_id);
    } else if constexpr (kIsBlock) {
      load_block(smem_addr, regs_ptr, iter_id);
    } else if constexpr (Ctx::kUseMmaGroupScaleLayout1) {
      load_mma_layout1(smem_addr, regs_ptr, iter_id);
    } else if constexpr (!kUseFusedE8m0Scale && (kIsChannel || (!kUseWgmma && ElementA::kBits != 16))) {
      load_layout2(smem_addr, regs_ptr, iter_id);
    } else {
      load_layout1(smem_addr, regs_ptr, iter_id);
    }
  }

  CUDA_INLINE
  void load_wgmma_ss(uint32_t smem_addr, uint32_t *regs_ptr, int32_t iter_id) {
    constexpr uint32_t kScalesPerFragment = kIsChannel ? 4 : 2;
    using LoadType = typename LoadTypeChooser<kScalesPerFragment * ElementBS::kBits / 8>::Type;
    LoadType *destination = reinterpret_cast<LoadType *>(regs_ptr);
    PRAGMA_UNROLL
    for (uint32_t j = 0; j < WarpShape::N / 16; ++j) {
      uint32_t tile = ctx.wgmma_ss_n_tile(j);
      uint32_t offset;
      if constexpr (kIsChannel)
        offset = tile / 2 * 8 + ctx.lane_id() / 8 * 2 + tile % 2;
      else
        offset = tile / 4 * 32 + ctx.lane_id() / 4 * 4 + tile % 4;
      if constexpr (!kIsChannel && kGroupSize < BlockShape::K)
        offset += (ctx.k_warp_offset() + iter_id * kPartMmaShapeK) / kGroupSize * BlockShape::N / kScalesPerFragment;
      destination[j] = ld_shared_val<LoadType>(smem_addr + offset * sizeof(LoadType));
    }
  }

  CUDA_INLINE
  void load_packed_k(uint32_t smem_addr, uint32_t *regs_ptr, uint32_t iter_id) {
    static_assert(kUseWgmma && ElementBS::kBits == 8);
    static_assert(kGroupSize >= kPartMmaShapeK);
    static_assert(WarpShape::K % (2 * kPartMmaShapeK) == 0);
    constexpr uint32_t kNumKSlabs = WarpShape::K / kPartMmaShapeK;
    const uint32_t n_tile = ctx.n_warp_offset() / 16 + iter_id;
    // Layout1 packs the two N8 scale rows used by an N16 RS fragment.
    const uint32_t n_index = ctx.lane_id() / 4 * 4 + n_tile % 4 + n_tile / 4 * 32;
    PRAGMA_UNROLL
    for (uint32_t slab = 0; slab < kNumKSlabs; slab += 2) {
      const uint32_t k_base = ctx.k_warp_offset() + slab * kPartMmaShapeK;
      const uint32_t group0 = k_base / kGroupSize;
      const uint32_t group1 = (k_base + kPartMmaShapeK) / kGroupSize;
      uint16_t s0 = ld_shared_val<uint16_t>(smem_addr + (group0 * BlockShape::N / 2 + n_index) * sizeof(uint16_t));
      uint16_t s1 = ld_shared_val<uint16_t>(smem_addr + (group1 * BlockShape::N / 2 + n_index) * sizeof(uint16_t));
      regs_ptr[slab / 2] = uint32_t(s0) | (uint32_t(s1) << 16);
    }
  }

  CUDA_INLINE
  void load_block(uint32_t smem_addr, uint32_t *regs_ptr, int32_t iter_id) {
    static_assert(kGroupSizeN >= 64);

    if constexpr (Ctx::kUseWgmmaSsNLayout) {
      uint32_t group = (ctx.k_warp_offset() + iter_id * kPartMmaShapeK) / kGroupSize;
      PRAGMA_UNROLL
      for (uint32_t j = 0; j < WarpShape::N / 16; ++j) {
        uint32_t idx = group * CEIL_DIV(BlockShape::N, kGroupSizeN) + ctx.wgmma_ss_n_tile(j) * 16 / kGroupSizeN;
        regs_ptr[j] = ld_shared_val<uint32_t>(smem_addr + idx * sizeof(uint32_t));
      }
      return;
    }
    uint32_t index = ctx.n_warp_offset() / kGroupSizeN;
    if constexpr (BlockShape::K >= kGroupSize) {
      uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
      uint32_t group_index = k_index / kGroupSize;
      index += group_index * CEIL_DIV(BlockShape::N, kGroupSizeN);
    }
    regs_ptr[0] = ld_shared_val<uint32_t>(smem_addr + index * sizeof(uint32_t));
  };

  CUDA_INLINE
  void load_mma_layout1(uint32_t smem_addr, uint32_t *regs_ptr, int32_t iter_id) {
    static_assert(BlockShape::N >= 64);
    constexpr uint32_t kScalesPerParity = WarpShape::N / 8;
    constexpr uint32_t kBytesPerParity = kScalesPerParity * ElementBS::kBits / 8;
    using LoadType = typename LoadTypeChooser<kBytesPerParity>::Type;
    constexpr uint32_t kLoadsPerParity = kBytesPerParity / sizeof(LoadType);

    uint32_t n_base = ctx.n_warp_offset();
    uint32_t offset = n_base / 64 * 64 + ctx.lane_id() % 4 * 16 + n_base % 64 / 8;
    if constexpr (kGroupSize < BlockShape::K) {
      uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
      offset += k_index / kGroupSize * BlockShape::N;
    }
    LoadType *destination = reinterpret_cast<LoadType *>(regs_ptr);

    // Keep even and odd N channels in separate register sequences. Conversion
    // preserves this order; accumulator updates select the corresponding scale.
    PRAGMA_UNROLL
    for (uint32_t parity = 0; parity < 2; ++parity) {
      const uint32_t parity_addr = smem_addr + (offset + parity * 8) * ElementBS::kBits / 8;
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < kLoadsPerParity; ++i) {
        destination[parity * kLoadsPerParity + i] = ld_shared_val<LoadType>(parity_addr + i * sizeof(LoadType));
      }
    }
  }

  CUDA_INLINE
  void load_layout1(uint32_t smem_addr, uint32_t *regs_ptr, int32_t iter_id) {
    static_assert(BlockShape::N >= 64);
    uint32_t lane_id = ctx.lane_id();
    uint32_t n_warp_id = ctx.n_warp_id();

    using LoadType = typename LoadTypeChooser<WarpShape::N / 8 * ElementBS::kBits / 8>::Type;
    constexpr uint32_t kNumWarpsPerPackBlock = 64 / WarpShape::N;
    constexpr uint32_t kPackBlockSize = 64 * ElementBS::kBits / 8 / sizeof(LoadType);
    uint32_t pack_block_id = n_warp_id / kNumWarpsPerPackBlock;

    uint32_t s_sh_rd = (lane_id / 4) * kNumWarpsPerPackBlock + n_warp_id % kNumWarpsPerPackBlock + pack_block_id * kPackBlockSize;

    if constexpr (kGroupSize < BlockShape::K) {
      uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
      uint32_t group_index = k_index / kGroupSize;
      s_sh_rd += group_index * (kSmemStride * 16 / sizeof(LoadType));
    };

    reinterpret_cast<LoadType *>(regs_ptr)[0] = ld_shared_val<LoadType>(smem_addr + s_sh_rd * sizeof(LoadType));
  }

  CUDA_INLINE
  void load_layout2(uint32_t smem_addr, uint32_t *regs_ptr, int32_t iter_id) {
    uint32_t lane_id = ctx.lane_id();
    uint32_t n_warp_id = ctx.n_warp_id();

    using LoadType = typename LoadTypeChooser<MIN(WarpShape::N, 32) / 4 * ElementBS::kBits / 8>::Type;
    constexpr uint32_t kNumWarpsPerPackBlock = 32 / MIN(WarpShape::N, 32);
    constexpr uint32_t kPackBlockSize = 32 * ElementBS::kBits / 8 / sizeof(LoadType);

    uint32_t pack_block_id = n_warp_id / kNumWarpsPerPackBlock;
    uint32_t s_sh_rd = (kIsChannel && kUseWgmma) ? (lane_id / 8) : (lane_id % 4);
    s_sh_rd = s_sh_rd * kNumWarpsPerPackBlock + n_warp_id % kNumWarpsPerPackBlock + pack_block_id * kPackBlockSize * CEIL_DIV(WarpShape::N, 32);

    if constexpr (kGroupSize < BlockShape::K) {
      uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
      uint32_t group_index = k_index / kGroupSize;
      s_sh_rd += group_index * (kSmemStride * 16 / sizeof(LoadType));
    };

    const uint32_t base_addr = smem_addr + s_sh_rd * sizeof(LoadType);
    LoadType *reg_ptr_load = reinterpret_cast<LoadType *>(regs_ptr);

    PRAGMA_UNROLL
    for (uint32_t j = 0; j < CEIL_DIV(WarpShape::N, 32); j++) {
      reg_ptr_load[j] = ld_shared_val<LoadType>(base_addr + kPackBlockSize * j * sizeof(LoadType));
    }
  };
};
