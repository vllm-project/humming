#pragma once

#include <humming/encoding/decoder.cuh>
#include <humming/utils/all.cuh>


template <class Ctx>
class S2RMemoryLoaderB {
private:
  using BlockShape = typename Ctx::BlockShape;
  using WarpShape = typename Ctx::WarpShape;
  using ElementA = typename Ctx::ElementA;
  using ElementQB = typename Ctx::ElementQB;

  static constexpr uint32_t N_WARPS = Ctx::N_WARPS;
  static constexpr uint32_t K_WARPS = Ctx::K_WARPS;

  static constexpr bool kIsWarpHalfGroup = WarpShape::N == ElementA::kBits * 2;
  static constexpr bool kLoadHalfGroup = ElementQB::kBits % 2 == 0 && kIsWarpHalfGroup && !Ctx::kUsePackedKLayout;
  static constexpr uint32_t TRUE_N_WARPS = kIsWarpHalfGroup ? N_WARPS / 2 : N_WARPS;
  static constexpr uint32_t kSmemStride = BlockShape::N * Ctx::kPartMmaShapeK * Ctx::kWeightStorageBits / 32 / 4 * (Ctx::kUsePackedKLayout ? 2 : 1);
  static constexpr uint32_t kNumIntsPerThread = ElementQB::kBits / (kLoadHalfGroup ? 2 : 1);
  using LoadType = typename LoadTypeChooser<kNumIntsPerThread * 4>::Type;
  static constexpr uint32_t kLoadIters = kNumIntsPerThread / (sizeof(LoadType) / 4);

  static constexpr bool kIsEncodedWeight = Ctx::kWeightEncoding != WeightEncoding::NONE;
  using Decoder = WeightDecoder<Ctx::kWeightEncoding>;

  static constexpr bool kHasDynamicWarpGroup = Ctx::kUseUmma && N_WARPS > 4;
  static constexpr bool kUseCachedDefaultAddr =
      !kHasDynamicWarpGroup && !Ctx::kUseLdmatrixDequant && !Ctx::kUseRawWeight &&
      !Ctx::kUseFlatWeight && !Ctx::kUsePackedKLayout && !Ctx::kUseWgmmaSs && !kIsEncodedWeight;
  static constexpr bool kUseCachedPackedKAddr =
      !Ctx::kUseLdmatrixDequant && !Ctx::kUseRawWeight && !Ctx::kUseFlatWeight &&
      Ctx::kUsePackedKLayout && !Ctx::kUseWgmmaSs;

  Ctx &ctx;
  uint32_t stage0_b_addr = 0;

  CUDA_INLINE uint32_t default_thread_byte_offset() {
    uint32_t warp_id = ctx.warp_id();
    uint32_t n_warp_id = ctx.n_warp_id();
    if (kIsWarpHalfGroup) n_warp_id = n_warp_id / 2;
    uint32_t lane_id = ctx.lane_id();
    constexpr uint32_t warp_weight_blocks = MAX(WarpShape::N / (ElementA::kBits * 4), 1);
    uint32_t idx = warp_weight_blocks * 32 * n_warp_id + lane_id;
    if constexpr (K_WARPS > 1) {
      idx = TRUE_N_WARPS * 32 * warp_weight_blocks * Ctx::kWarpIters * ctx.k_warp_id() + idx;
    }
    uint32_t smem_start_idx = idx * kLoadIters;
    uint32_t elem_offset = kLoadHalfGroup ? (smem_start_idx * 2 + (warp_id % 2) * kLoadIters) : smem_start_idx;
    return elem_offset * sizeof(LoadType);
  }

  // Encoded weights: each lane loads its Decoder::kLaneBytes of every weight block (half of
  // them for a half group) and expands them into the plain ElementQB words.
  CUDA_INLINE
  void load_encoded(uint32_t stage_id, uint32_t *regs_ptr, uint32_t iter_id) {
    static_assert(ElementA::kBits == 16 && Decoder::kStorageBits == Ctx::kWeightStorageBits);
    constexpr uint32_t warp_weight_blocks = MAX(WarpShape::N / (ElementA::kBits * 4), 1);
    constexpr uint32_t kBlockBytes = Ctx::kWeightStorageBits * 128;
    constexpr uint32_t kLoadBytes = kLoadHalfGroup ? Decoder::kLaneBytes / 2 : Decoder::kLaneBytes;
    using EncodedLoadType = typename LoadTypeChooser<kLoadBytes>::Type;
    constexpr uint32_t kLoads = kLoadBytes / sizeof(EncodedLoadType);

    uint32_t n_warp_id = kIsWarpHalfGroup ? ctx.n_warp_id() / 2 : ctx.n_warp_id();
    uint32_t block = warp_weight_blocks * n_warp_id;
    if constexpr (K_WARPS > 1) block += TRUE_N_WARPS * warp_weight_blocks * Ctx::kWarpIters * ctx.k_warp_id();
    uint32_t offset = block * kBlockBytes + Decoder::lane_byte_offset(ctx.lane_id());
    if constexpr (kLoadHalfGroup) offset += ctx.warp_id() % 2 * kLoadBytes;
    const uint32_t base_addr = ctx.smem_stage_b_addr(stage_id) + offset + iter_id * kSmemStride * sizeof(int4);

    PRAGMA_UNROLL
    for (uint32_t i = 0; i < warp_weight_blocks; i++) {
      EncodedLoadType units[kLoads];
      PRAGMA_UNROLL
      for (uint32_t j = 0; j < kLoads; j++) {
        units[j] = ld_shared_val<EncodedLoadType>(base_addr + i * kBlockBytes + j * sizeof(EncodedLoadType));
      }
      Decoder::template decode<kNumIntsPerThread>(reinterpret_cast<const uint32_t *>(units), regs_ptr + i * kNumIntsPerThread, ctx.lane_id());
    }
  }

public:
  CUDA_INLINE S2RMemoryLoaderB(Ctx &ctx) : ctx(ctx) {
    if constexpr (kUseCachedDefaultAddr) {
      stage0_b_addr = ctx.smem_stage_b_addr(0) + default_thread_byte_offset();
    } else if constexpr (kUseCachedPackedKAddr) {
      uint32_t base_addr = ctx.smem_stage_b_addr(0);
      constexpr uint32_t kKChunks = WarpShape::K / 64;
      constexpr uint32_t kPlane = N_WARPS * (WarpShape::N / 16) * 32;
      uint32_t idx = ctx.n_warp_id() * (WarpShape::N / 16) * 32 + ctx.lane_id();
      if constexpr (K_WARPS > 1) {
        idx += kPlane * kKChunks * ctx.k_warp_id();
      }
      stage0_b_addr = base_addr + idx * kLoadIters * sizeof(LoadType);
    }
  }

  CUDA_INLINE
  void load_packed_k(uint32_t stage_id, uint32_t *regs_ptr, uint32_t iter_id) {
    static_assert(Ctx::kPartMmaShapeK == 32);
    static_assert(ElementA::kBits == 8);
    static_assert(Ctx::kUseWgmma);
    static_assert(Ctx::kWarpIters == WarpShape::N / 16);
    static_assert(WarpShape::K == 128);

    constexpr uint32_t kKChunks = WarpShape::K / 64;
    constexpr uint32_t kPlane = N_WARPS * (WarpShape::N / 16) * 32;
    const uint32_t base_addr =
        stage0_b_addr + stage_id * Ctx::kStageStride + iter_id * 32 * kLoadIters * sizeof(LoadType);
    LoadType *reg_ptr_load = reinterpret_cast<LoadType *>(regs_ptr);

    PRAGMA_UNROLL
    for (uint32_t kc = 0; kc < kKChunks; kc++) {
      PRAGMA_UNROLL
      for (uint32_t j = 0; j < kLoadIters; j++) {
        uint32_t byte_offset = (kc * kPlane * kLoadIters + j) * sizeof(LoadType);
        reg_ptr_load[kc * kLoadIters + j] = ld_shared_val<LoadType>(base_addr + byte_offset);
      }
    }
  }

  CUDA_INLINE
  void load_native(uint32_t stage_id, uint32_t *regs_ptr, uint32_t iter_id) {
    if constexpr (USE_PPU && Ctx::kUseCpAsync && !Ctx::kUseTmaB)
      return load_raw_aiu(stage_id, regs_ptr, iter_id);
    constexpr uint32_t kSwizzleInt4s = MIN(8u, BlockShape::K * ElementQB::kBits / 128);
    const uint32_t stage_addr = ctx.smem_stage_b_addr(stage_id);
    uint32_t smem_base = stage_addr / 128;
    uint32_t lane_id = ctx.lane_id();
    constexpr uint32_t kRowsPerLoad = USE_PPU ? 16 : 8;
    PRAGMA_UNROLL
    for (uint32_t n = 0; n < WarpShape::N / kRowsPerLoad; ++n) {
      uint32_t row = ctx.n_warp_offset() + n * kRowsPerLoad + lane_id % 8;
      if constexpr (USE_PPU) row += lane_id / 16 * 8;
      uint32_t col = (ctx.k_warp_offset() * ElementQB::kBits / 256 + iter_id) * 2 + (lane_id / 8) % 2;
      uint32_t offset = (col / kSwizzleInt4s * BlockShape::N + row) * kSwizzleInt4s + col % kSwizzleInt4s;
      uint32_t swizzled_offset = offset ^ ((smem_base + offset / 8) % kSwizzleInt4s);
      if constexpr (Ctx::kUseFlatWeight) swizzled_offset = col * BlockShape::N + row;
      ld_shared<kRowsPerLoad / 4>(stage_addr + swizzled_offset * sizeof(int4), reinterpret_cast<int4 *>(regs_ptr + n * kRowsPerLoad / 4));
    }
  }

  CUDA_INLINE
  void load_raw_aiu(uint32_t stage_id, uint32_t *regs_ptr, uint32_t iter_id) {
    constexpr uint32_t kSwizzleInt4s = MIN(8u, BlockShape::K * ElementQB::kBits / 128);
    uint32_t col = (ctx.k_warp_offset() * ElementQB::kBits / 256 + iter_id) * 2;
    const uint32_t slab_addr =
        ctx.smem_stage_b_addr(stage_id) + col / kSwizzleInt4s * BlockShape::N * kSwizzleInt4s * sizeof(int4);
    PRAGMA_UNROLL
    for (uint32_t n = 0; n < WarpShape::N / 16; ++n) {
      aiu_ld_shared<4>(slab_addr, regs_ptr + n * 4, BlockShape::N,
                       ctx.n_warp_offset() + n * 16, col % kSwizzleInt4s * sizeof(int4));
    }
  }

  CUDA_INLINE
  void load_dequant(uint32_t stage_id, uint32_t *regs_ptr, uint32_t iter_id) {
    constexpr uint32_t kSwizzleInt4s = MIN(8u, BlockShape::K * ElementQB::kBits / 128);
    constexpr uint32_t kRowsPerLoad = Ctx::kUseWgmma ? 16 : 8;
    const uint32_t smem_base = ctx.smem_stage_b_addr(stage_id);
    uint32_t lane_id = ctx.lane_id();
    uint32_t col = ctx.k_warp_offset() * ElementQB::kBits / 128 + iter_id;
    uint32_t half = lane_id / kRowsPerLoad % 2;
    PRAGMA_UNROLL
    for (uint32_t n = 0; n < WarpShape::N / kRowsPerLoad; ++n) {
      uint32_t row = ctx.n_warp_offset() + n * kRowsPerLoad + lane_id % kRowsPerLoad;
      uint32_t offset = (col / kSwizzleInt4s * BlockShape::N + row) * kSwizzleInt4s + col % kSwizzleInt4s;
      offset ^= (smem_base / 128 + offset / 8) % kSwizzleInt4s;
      if constexpr (Ctx::kUseFlatWeight) offset = col * BlockShape::N + row;
      ld_shared_dequant<ElementQB::kBits, kRowsPerLoad / 4, Ctx::kUseNativeLdmatrixDequant>(
          smem_base + offset * 16 + half * 8, regs_ptr + n * kRowsPerLoad / 4);
    }
  }

  CUDA_INLINE
  void load(uint32_t stage_id, uint32_t *regs_ptr, uint32_t iter_id) {
    if constexpr (Ctx::kUseLdmatrixDequant) return load_dequant(stage_id, regs_ptr, iter_id);
    if constexpr (Ctx::kUseRawWeight || Ctx::kUseFlatWeight) return load_native(stage_id, regs_ptr, iter_id);
    if constexpr (Ctx::kUsePackedKLayout) return load_packed_k(stage_id, regs_ptr, iter_id);
    if constexpr (kIsEncodedWeight) return load_encoded(stage_id, regs_ptr, iter_id);

    constexpr uint32_t warp_weight_blocks = MAX(WarpShape::N / (ElementA::kBits * 4), 1);
    constexpr uint32_t stride = kLoadHalfGroup ? (64 * kLoadIters) : (32 * kLoadIters);
    uint32_t stage_addr;
    if constexpr (kUseCachedDefaultAddr) {
      stage_addr = stage0_b_addr + stage_id * Ctx::kStageStride;
    } else {
      stage_addr = ctx.smem_stage_b_addr(stage_id) + default_thread_byte_offset();
    }
    const uint32_t base_addr = stage_addr + iter_id * kSmemStride * sizeof(int4);
    LoadType *reg_ptr_load = reinterpret_cast<LoadType *>(regs_ptr);

    PRAGMA_UNROLL
    for (uint32_t i = 0; i < warp_weight_blocks; i++) {
      PRAGMA_UNROLL
      for (uint32_t j = 0; j < kLoadIters; j++) {
        uint32_t byte_offset = (stride * i + j) * sizeof(LoadType);
        reg_ptr_load[i * kLoadIters + j] = ld_shared_val<LoadType>(base_addr + byte_offset);
      }
    }
  };
};
