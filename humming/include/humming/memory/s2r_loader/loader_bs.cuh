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

  static constexpr bool kHasDynamicWarpGroup = Ctx::kUseUmma && N_WARPS > 4;
  static constexpr bool kHasStageBS =
      Ctx::kWeightScaleGroupSize > 0 && (Ctx::kIsGroupWeightScale || Ctx::kIsBlockWeightScale);
  static constexpr bool kUsesPlainStageLayout =
      kHasStageBS && !kHasDynamicWarpGroup && !kUseMxmma && !Ctx::kUseWgmmaSsNLayout &&
      !(Ctx::kUsePackedKLayout && kUseFusedE8m0Scale) && !kIsBlock && !Ctx::kUseMmaGroupScaleLayout1;
  static constexpr bool kUseCachedLayout2 =
      kUsesPlainStageLayout && !kUseFusedE8m0Scale && !kIsChannel && !kUseWgmma && ElementA::kBits != 16;
  static constexpr bool kUseCachedLayout1 = kUsesPlainStageLayout && !kUseCachedLayout2;
  static constexpr uint32_t kCodeBits = Ctx::kExpandWeightScaleCodes ? 0 : Ctx::kWeightScaleCodeBits;
  static constexpr uint32_t kCodeOffset = Ctx::kWeightScaleCodeOffset;
  static_assert(!kCodeBits || !kUseMxmma);

  Ctx &ctx;
  uint32_t stage0_bs_offset = 0;

  // Loads sizeof(T) scale bytes at byte `offset` of a scale tile, expanding
  // packed scale codes into those bytes when they are enabled.
  template <typename T>
  CUDA_INLINE T load_scales(uint32_t tile_addr, uint32_t offset) {
    if constexpr (kCodeBits == 0) {
      return ld_shared_val<T>(tile_addr + offset);
    } else {
      constexpr uint32_t kTotalCodeBits = sizeof(T) * kCodeBits;
      constexpr uint32_t kCodeMask = (1u << (4 * kCodeBits)) - 1;
      const uint32_t code_addr = tile_addr + offset * kCodeBits / 8;
      uint32_t codes[CEIL_DIV(kTotalCodeBits, 32)];
      if constexpr (kTotalCodeBits >= 32) {
        using CodeType = typename LoadTypeChooser<kTotalCodeBits / 8>::Type;
        *reinterpret_cast<CodeType *>(codes) = ld_shared_val<CodeType>(code_addr);
      } else if constexpr (kTotalCodeBits == 16) {
        codes[0] = ld_shared_val<uint16_t>(code_addr);
      } else {
        codes[0] = uint32_t(ld_shared_val<uint8_t>(code_addr)) >> (offset * kCodeBits % 8);
      }

      uint32_t words[CEIL_DIV(sizeof(T), 4)];
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < CEIL_DIV(sizeof(T), 4); i++) {
        const uint32_t bit = i * 4 * kCodeBits;
        const uint32_t x = (codes[bit / 32] >> (bit % 32)) & kCodeMask;
        uint32_t bytes;
        if constexpr (kCodeBits == 2) {
          bytes = (x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303;
        } else {
          bytes = __byte_perm(x, x >> 4, 0x5140) & 0x0F0F0F0F;
        }
        words[i] = bytes + kCodeOffset * 0x01010101;
      }
      T val;
      memcpy(&val, words, sizeof(T));
      return val;
    }
  }

public:
  CUDA_INLINE S2RMemoryLoaderBS(Ctx &ctx) : ctx(ctx) {
    if constexpr (kUseCachedLayout1) {
      using LoadType = typename LoadTypeChooser<WarpShape::N / 8 * ElementBS::kBits / 8>::Type;
      constexpr uint32_t kNumWarpsPerPackBlock = 64 / WarpShape::N;
      constexpr uint32_t kPackBlockSize = 64 * ElementBS::kBits / 8 / sizeof(LoadType);
      uint32_t lane_id = ctx.lane_id();
      uint32_t n_warp_id = ctx.n_warp_id();
      uint32_t pack_block_id = n_warp_id / kNumWarpsPerPackBlock;
      uint32_t s_sh_rd = (lane_id / 4) * kNumWarpsPerPackBlock + n_warp_id % kNumWarpsPerPackBlock +
                         pack_block_id * kPackBlockSize;
      stage0_bs_offset = s_sh_rd * sizeof(LoadType);
    } else if constexpr (kUseCachedLayout2) {
      using LoadType = typename LoadTypeChooser<MIN(WarpShape::N, 32) / 4 * ElementBS::kBits / 8>::Type;
      constexpr uint32_t kNumWarpsPerPackBlock = 32 / MIN(WarpShape::N, 32);
      constexpr uint32_t kPackBlockSize = 32 * ElementBS::kBits / 8 / sizeof(LoadType);
      uint32_t lane_id = ctx.lane_id();
      uint32_t n_warp_id = ctx.n_warp_id();
      uint32_t pack_block_id = n_warp_id / kNumWarpsPerPackBlock;
      uint32_t s_sh_rd = (lane_id % 4) * kNumWarpsPerPackBlock + n_warp_id % kNumWarpsPerPackBlock +
                         pack_block_id * kPackBlockSize * CEIL_DIV(WarpShape::N, 32);
      stage0_bs_offset = s_sh_rd * sizeof(LoadType);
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

  CUDA_INLINE
  void load(uint32_t stage_id, uint32_t *regs_ptr, int32_t iter_id) {
    if constexpr (kUseCachedLayout1) {
      using LoadType = typename LoadTypeChooser<WarpShape::N / 8 * ElementBS::kBits / 8>::Type;
      uint32_t group_byte_offset = 0;
      if constexpr (kGroupSize < BlockShape::K) {
        uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
        group_byte_offset = (k_index / kGroupSize) * (kSmemStride * 16);
      }
      const uint32_t tile_addr = ctx.smem_stage_bs_addr(0) + stage_id * Ctx::kStageStride;
      reinterpret_cast<LoadType *>(regs_ptr)[0] = load_scales<LoadType>(tile_addr, stage0_bs_offset + group_byte_offset);
    } else if constexpr (kUseCachedLayout2) {
      using LoadType = typename LoadTypeChooser<MIN(WarpShape::N, 32) / 4 * ElementBS::kBits / 8>::Type;
      constexpr uint32_t kPackBlockSize = 32 * ElementBS::kBits / 8 / sizeof(LoadType);
      uint32_t group_byte_offset = 0;
      if constexpr (kGroupSize < BlockShape::K) {
        uint32_t k_index = ctx.k_warp_offset() + iter_id * kPartMmaShapeK;
        group_byte_offset = (k_index / kGroupSize) * (kSmemStride * 16);
      }
      const uint32_t tile_addr = ctx.smem_stage_bs_addr(0) + stage_id * Ctx::kStageStride;
      const uint32_t offset = stage0_bs_offset + group_byte_offset;
      LoadType *dst = reinterpret_cast<LoadType *>(regs_ptr);
      PRAGMA_UNROLL
      for (uint32_t j = 0; j < CEIL_DIV(WarpShape::N, 32); j++) {
        dst[j] = load_scales<LoadType>(tile_addr, offset + kPackBlockSize * j * sizeof(LoadType));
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
      destination[j] = load_scales<LoadType>(smem_addr, offset * sizeof(LoadType));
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
      uint16_t s0 = load_scales<uint16_t>(smem_addr, (group0 * BlockShape::N / 2 + n_index) * sizeof(uint16_t));
      uint16_t s1 = load_scales<uint16_t>(smem_addr, (group1 * BlockShape::N / 2 + n_index) * sizeof(uint16_t));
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
      const uint32_t parity_offset = (offset + parity * 8) * ElementBS::kBits / 8;
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < kLoadsPerParity; ++i) {
        destination[parity * kLoadsPerParity + i] = load_scales<LoadType>(smem_addr, parity_offset + i * sizeof(LoadType));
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

    reinterpret_cast<LoadType *>(regs_ptr)[0] = load_scales<LoadType>(smem_addr, s_sh_rd * sizeof(LoadType));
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

    LoadType *reg_ptr_load = reinterpret_cast<LoadType *>(regs_ptr);

    PRAGMA_UNROLL
    for (uint32_t j = 0; j < CEIL_DIV(WarpShape::N, 32); j++) {
      reg_ptr_load[j] = load_scales<LoadType>(smem_addr, (s_sh_rd + kPackBlockSize * j) * sizeof(LoadType));
    }
  };
};
