#pragma once

#include <humming/utils/base.cuh>

#if HUMMING_MMA_TYPE_ID == 2
#define IF_USE_UMMA(x) x
#else
#define IF_USE_UMMA(x)
#endif

// Conditional member macros: when the condition is false, the member is completely eliminated.

#if HUMMING_IS_GROUP_INPUT_SCALE && HUMMING_BLOCK_SHAPE_M % 128 == 0
#define HUMMING_UMMA_INPLACE_INPUT_SCALE 1
#else
#define HUMMING_UMMA_INPLACE_INPUT_SCALE 0
#endif

#if HUMMING_IS_GROUP_WEIGHT_SCALE && HUMMING_BLOCK_SHAPE_N >= 128 && HUMMING_BLOCK_SHAPE_K % (4 * HUMMING_WEIGHT_SCALE_GROUP_SIZE) == 0
#define HUMMING_UMMA_DIRECT_WEIGHT_SCALE 1
#else
#define HUMMING_UMMA_DIRECT_WEIGHT_SCALE 0
#endif

#if HUMMING_USE_UMMA_SS && HUMMING_USE_BLOCK_SCALED_MMA && \
    ((HUMMING_IS_GROUP_INPUT_SCALE && !HUMMING_UMMA_INPLACE_INPUT_SCALE) || \
     (HUMMING_IS_GROUP_WEIGHT_SCALE && !HUMMING_UMMA_DIRECT_WEIGHT_SCALE))
#define IF_HAS_UMMA_SCALE_SCRATCH(x) x
#else
#define IF_HAS_UMMA_SCALE_SCRATCH(x)
#endif

#if HUMMING_HAS_INPUT_SCALE && HUMMING_INPUT_SCALE_GROUP_SIZE > 0
#define IF_HAS_STAGE_INPUT_SCALE(x) x
#else
#define IF_HAS_STAGE_INPUT_SCALE(x)
#endif

#if HUMMING_WEIGHT_SCALE_GROUP_SIZE > 0
#define IF_HAS_STAGE_WEIGHT_SCALE(x) x
#else
#define IF_HAS_STAGE_WEIGHT_SCALE(x)
#endif

#if HUMMING_HAS_ZERO_POINT && !HUMMING_IS_CHANNEL_WEIGHT_SCALE
#define IF_HAS_STAGE_ZERO_POINT(x) x
#else
#define IF_HAS_STAGE_ZERO_POINT(x)
#endif

#if HUMMING_HAS_ZERO_POINT && HUMMING_IS_CHANNEL_WEIGHT_SCALE
#define IF_HAS_CHANNEL_ZERO_POINT(x) x
#else
#define IF_HAS_CHANNEL_ZERO_POINT(x)
#endif

#if HUMMING_IS_CHANNEL_WEIGHT_SCALE
#define IF_HAS_CHANNEL_WEIGHT_SCALE(x) x
#else
#define IF_HAS_CHANNEL_WEIGHT_SCALE(x)
#endif

#if HUMMING_IS_CHANNEL_WEIGHT_SCALE_2
#define IF_HAS_CHANNEL_WEIGHT_SCALE_2(x) x
#else
#define IF_HAS_CHANNEL_WEIGHT_SCALE_2(x)
#endif

#if HUMMING_HAS_BIAS
#define IF_HAS_BIAS(x) x
#else
#define IF_HAS_BIAS(x)
#endif

#if (HUMMING_HAS_INPUT_SCALE && HUMMING_INPUT_SCALE_GROUP_SIZE == 0 && !HUMMING_IS_TENSOR_INPUT_SCALE) || (HUMMING_MMA_TYPE_ID != 2 && HUMMING_HAS_INPUT_SCALE_2 && !HUMMING_IS_TENSOR_INPUT_SCALE_2)
#define IF_HAS_CHANNEL_INPUT_SCALE(x) x
#else
#define IF_HAS_CHANNEL_INPUT_SCALE(x)
#endif

#if HUMMING_IS_INDEXED_GEMM
#define IF_IS_INDEXED_GEMM(x) x
#else
#define IF_IS_INDEXED_GEMM(x)
#endif

#if HUMMING_IS_GROUPED_GEMM
#define IF_IS_GROUPED_GEMM(x) x
#else
#define IF_IS_GROUPED_GEMM(x)
#endif

#if HUMMING_IS_GROUPED_GEMM && HUMMING_RASTER_GROUP_M > 1
#define IF_USE_GROUPED_RASTER(x) x
#else
#define IF_USE_GROUPED_RASTER(x)
#endif

#if HUMMING_IS_GROUPED_CONTIGUOUS_GEMM
#define IF_IS_GROUPED_CONTIGUOUS_GEMM(x) x
#else
#define IF_IS_GROUPED_CONTIGUOUS_GEMM(x)
#endif

#if HUMMING_MMA_TYPE_ID == 2 || HUMMING_USE_WARP_SPEC || HUMMING_USE_TMA
#define IF_USE_MBARRIER(x) x
#else
#define IF_USE_MBARRIER(x)
#endif

#if HUMMING_USE_WARP_SPEC
#define IF_USE_WARP_SPEC(x) x
#else
#define IF_USE_WARP_SPEC(x)
#endif

#if HUMMING_USE_GATHERED_K
#define IF_USE_GATHERED_K(x) x
#else
#define IF_USE_GATHERED_K(x)
#endif


template <
    class MmaOpClass,
    class BlockShape, class WarpShape,
    class ElementA, class ElementQB, class ElementBS,
    class LayerConfig, class ComputeConfig, class TuningConfig>
struct SharedStorage {
private:
  static_assert(!ComputeConfig::kUseBatchInvariant || !TuningConfig::kUseStreamK);
  static_assert(!ComputeConfig::kUseBatchInvariant || BlockShape::K == WarpShape::K);

  static constexpr bool kUseBlockScaledMma = LayerConfig::kUseBlockScaledMma;
  static constexpr bool kHasInputScale = LayerConfig::kHasInputScale;
  static constexpr bool kHasInputScale2 = LayerConfig::kHasInputScale2;
  static constexpr bool kIsChannelInputScale = kHasInputScale && !LayerConfig::kIsGroupInputScale && !LayerConfig::kIsTensorInputScale;
  static constexpr bool kIsChannelInputScale2 = TuningConfig::kMmaType != MmaType::UMMA && kHasInputScale2 && !LayerConfig::kIsTensorInputScale2;
  static constexpr bool kIsGroupInputScale = kHasInputScale && LayerConfig::kIsGroupInputScale;
  static constexpr bool kHasChannelInputScale = kIsChannelInputScale || kIsChannelInputScale2;
  static constexpr bool kIsChannelWeightScale = LayerConfig::kIsChannelWeightScale;
  static constexpr bool kIsChannelWeightScale2 = LayerConfig::kIsChannelWeightScale2;
  static constexpr bool kIsGroupWeightScale = LayerConfig::kIsGroupWeightScale;
  static constexpr bool kIsBlockWeightScale = LayerConfig::kIsBlockWeightScale;
  static constexpr bool kIsGroupOrBlockWeightScale = kIsGroupWeightScale || kIsBlockWeightScale;
  static constexpr bool kHasZeroPoint = LayerConfig::kHasZeroPoint;
  static constexpr bool kIsFpZeroPoint = LayerConfig::kIsFpZeroPoint;
  static constexpr bool kIsIndexedGemm = ComputeConfig::kGemmType == GemmType::INDEXED;
  static constexpr bool kIsGroupedGemm =
      ComputeConfig::kGemmType == GemmType::GROUPED_CONTIGUOUS ||
      ComputeConfig::kGemmType == GemmType::GROUPED_MASKED;

public:
  static constexpr uint32_t kNumExperts = LayerConfig::kNumExperts;
  static constexpr uint32_t kNumStages = TuningConfig::kNumStages;
  static constexpr uint32_t kNumMathMbarriers = kNumStages + 1;
  static constexpr uint32_t kPartMmaShapeK = 256 / ElementA::kBits;
  static constexpr uint32_t kNumWarpsDimK = BlockShape::K / WarpShape::K;
  static constexpr uint32_t kMmaCTypeBits = MmaOpClass::kCTypeBits;
  static constexpr uint32_t M_WARPS = (BlockShape::M / WarpShape::M);
  static constexpr uint32_t kWarpReduceBuffers = kNumWarpsDimK <= 4 ? kNumWarpsDimK - 1 : kNumWarpsDimK / 2;
  static constexpr uint32_t kWarpReduceSize = M_WARPS * 16 * BlockShape::N * kMmaCTypeBits / 128 * kWarpReduceBuffers;
  static constexpr uint32_t kOutputRows = TuningConfig::kOutputChunkRows ? MIN(TuningConfig::kOutputChunkRows, BlockShape::M) : BlockShape::M;
  static constexpr uint32_t kNumOutputWarpgroups = M_WARPS * (BlockShape::N / WarpShape::N) / 4;
  static constexpr bool kUseWarpgroupOutput = TuningConfig::kMmaType == MmaType::WGMMA && kNumOutputWarpgroups > 1 && !TuningConfig::kOutputChunkRows;
  static constexpr uint32_t kNumStreamKLocksPerTile = kUseWarpgroupOutput ? kNumOutputWarpgroups : 1;
  static constexpr uint32_t kOutputTileRows = kUseWarpgroupOutput ? WarpShape::M : kOutputRows;
  static constexpr uint32_t kWarpgroupStoreColumns = M_WARPS == 1 ? WarpShape::N * 4 : 64;
  static constexpr uint32_t kOutputTileColumns = kUseWarpgroupOutput ? kWarpgroupStoreColumns : (TuningConfig::kMmaType == MmaType::UMMA && TuningConfig::kOutputChunkRows ? 128 : BlockShape::N);
  static constexpr bool kUseDynamicOutputMap = TuningConfig::kUseTmaC && (kIsGroupedGemm || BlockShape::M % kOutputRows != 0);
  static constexpr uint32_t kOutputBuffers = TuningConfig::kMmaType == MmaType::UMMA && TuningConfig::kOutputChunkRows ? 2 : 1;
  static constexpr uint32_t kBlockOutputSize = kOutputBuffers * kOutputRows * BlockShape::N / 8;
  static constexpr uint32_t kNumZPBits = kIsFpZeroPoint ? 16 : MAX(4, static_next_power_of_2(ElementQB::kBits));

  static constexpr uint32_t kSmemStrideA = BlockShape::K * ElementA::kBits / 32 / 4;
  static constexpr uint32_t kSmemStrideB = BlockShape::N * kPartMmaShapeK * ElementQB::kBits / 32 / 4;
  static constexpr uint32_t kSmemStrideBS = BlockShape::N * ElementBS::kBits / 32 / 4;
  static constexpr uint32_t kSmemStrideBZP = BlockShape::N * kNumZPBits / 32 / 4;
  static constexpr uint32_t kSmemStrideBias = BlockShape::N * 16 / 32 / 4;

  static constexpr uint32_t kGroupSizeA = LayerConfig::kInputScaleGroupSize;
  static constexpr uint32_t kGroupSizeB = LayerConfig::kWeightScaleGroupSize;
  static constexpr uint32_t kNumGroupsA = kIsGroupInputScale ? CEIL_DIV(BlockShape::K, kGroupSizeA) : 0;
  static constexpr uint32_t kNumGroupsB = kIsGroupOrBlockWeightScale ? CEIL_DIV(BlockShape::K, kGroupSizeB) : 0;
  static constexpr uint32_t kScaleMAlignment = 4;
  static constexpr uint32_t kScaleBlockM = BlockShape::M + (kIsGroupedGemm ? kScaleMAlignment : 0);

  static constexpr uint32_t kStageSizeA = BlockShape::M / TuningConfig::kUmmaCtaGroupSize * kSmemStrideA;
  static constexpr bool kExpandUmmaWeight = TuningConfig::kUseUmmaSs && ElementA::kBits == 8 && ElementQB::kBits < 8;
  static constexpr uint32_t kWeightSmemBits = kExpandUmmaWeight ? 8 : ElementQB::kBits;
  // Expanded TMA coordinates are 128-element aligned; cover the leading K offset.
  static constexpr uint32_t kWeightKAlignment = BlockShape::K % 128 == 0 ? 128 : (BlockShape::K % 64 == 0 ? 64 : 32);
  static constexpr uint32_t kWeightStageK = kExpandUmmaWeight
                                                ? CEIL_DIV(BlockShape::K + 128 - kWeightKAlignment, 128) * 128
                                                : BlockShape::K;
  static constexpr uint32_t kUmmaScaleWords = CEIL_DIV(BlockShape::K, 4 * LayerConfig::kMmaScaleGroupSize);
  static constexpr uint32_t kUmmaWeightScaleRows = MAX(BlockShape::N, 128);
  static constexpr bool kUseUmmaDirectWeightScale = TuningConfig::kUseUmmaSs && kIsGroupWeightScale &&
                                                    BlockShape::N >= 128 && BlockShape::K % (4 * MAX(1u, kGroupSizeB)) == 0;
  static constexpr uint32_t kUmmaWeightScaleScratchRows = kIsGroupWeightScale && !kUseUmmaDirectWeightScale ? kUmmaWeightScaleRows : 0;
  static constexpr uint32_t kUmmaInputScaleRows = CEIL_DIV(BlockShape::M, 128) * 128;
  static constexpr bool kHasRowMajorInputScale = kIsGroupInputScale && !ComputeConfig::kUseMMajorInputScale;
  static constexpr bool kHasWholeInputScaleWords = BlockShape::K % (4 * MAX(1u, kGroupSizeA)) == 0;
  static constexpr bool kUseUmmaRowMajorSmemInputScale = TuningConfig::kMmaType == MmaType::UMMA && kHasRowMajorInputScale && kHasWholeInputScaleWords;
  static constexpr bool kUseUmmaWideRowInputScale = kUseUmmaRowMajorSmemInputScale && kUmmaScaleWords < 4;
  static constexpr bool kUseUmmaInplaceInputScale = TuningConfig::kUseUmmaSs && kIsGroupInputScale &&
                                                    BlockShape::M % 128 == 0;
  static constexpr uint32_t kUmmaInputScaleScratchRows = kIsGroupInputScale && !kUseUmmaInplaceInputScale ? kUmmaInputScaleRows : 0;
  static constexpr uint32_t kStageSizeUmmaScales = TuningConfig::kUseUmmaSs && kUseBlockScaledMma
                                                       ? kUmmaScaleWords * (kUmmaWeightScaleScratchRows + kUmmaInputScaleScratchRows) / 4
                                                       : 0;
  static constexpr uint32_t kWeightStageN = TuningConfig::kUseUmmaSs ? MAX(BlockShape::N, 128) : BlockShape::N;
  static constexpr uint32_t kStageSizeB = kWeightStageK * kWeightStageN * kWeightSmemBits / 128;
  static constexpr uint32_t kNumGroupsAStorage = CEIL_DIV(kNumGroupsA, 4) * 4;
  static constexpr uint32_t kBlockScaledStageSizeAS = CEIL_DIV(kNumGroupsAStorage * kScaleBlockM, sizeof(int4));
  static constexpr uint32_t kGroupStageSizeAS = kNumGroupsA * kScaleBlockM / 4;
  static constexpr uint32_t kPackedStageSizeAS = kUseBlockScaledMma ? kBlockScaledStageSizeAS : kGroupStageSizeAS;
  static constexpr uint32_t kStageSizeAS = kUseUmmaWideRowInputScale ? kScaleBlockM : kPackedStageSizeAS;
  static constexpr uint32_t kStageSizeBS = kUseBlockScaledMma && TuningConfig::kMmaType == MmaType::UMMA
                                               ? CEIL_DIV(kNumGroupsB, 4) * MAX(BlockShape::N, 128) / 4
                                               : kNumGroupsB * kSmemStrideBS;
  static constexpr uint32_t kStageSizeBZP = kNumGroupsB * kSmemStrideBZP;
  // Gathered K: the tile's whole scale block (every K group, BlockN scales each).
  static constexpr uint32_t kGatheredTileSizeBS = LayerConfig::kShapeK / 32 * BlockShape::N * ElementBS::kBits / 128;

  static constexpr uint32_t kChannelSizeAS = kHasChannelInputScale ? kScaleBlockM / 4 : 0;
  static constexpr uint32_t kChannelSizeBS = kIsChannelWeightScale ? kSmemStrideBS : 0;
  static constexpr uint32_t kChannelSizeBS2 = kIsChannelWeightScale2 ? kSmemStrideBias : 0;
  static constexpr uint32_t kChannelSizeBZP = (kIsChannelWeightScale && kHasZeroPoint) ? kSmemStrideBZP : 0;
  static constexpr uint32_t kBiasSize = LayerConfig::kHasBias ? kSmemStrideBias : 0;

  static constexpr uint32_t kStageBytesA = kStageSizeA * sizeof(int4);
  static constexpr uint32_t kStageBytesB = kStageSizeB * sizeof(int4);
  // TMA expansion reports the packed source bytes, not the padded SMEM bytes.
  static constexpr uint32_t kStageLoadBytesB = kWeightStageK * kWeightStageN * ElementQB::kBits / 8;
  static constexpr uint32_t kStageBytesAS = kStageSizeAS * sizeof(int4);
  // A row-major TMA box holds exactly the tile's rows, without the grouped padding rows.
  static constexpr uint32_t kStageTmaBytesAS = kUseUmmaRowMajorSmemInputScale ? kStageBytesAS / kScaleBlockM * BlockShape::M : kStageBytesAS;
  static constexpr uint32_t kStageBytesBS = kStageSizeBS * sizeof(int4);
  static constexpr uint32_t kStageBytesBZP = kStageSizeBZP * sizeof(int4);
  static constexpr uint32_t kChannelBytesAS = kChannelSizeAS * sizeof(int4);
  static constexpr uint32_t kChannelBytesBS = kChannelSizeBS * sizeof(int4);
  static constexpr uint32_t kChannelBytesBS2 = kChannelSizeBS2 * sizeof(int4);
  static constexpr uint32_t kChannelBytesBZP = kChannelSizeBZP * sizeof(int4);
  static constexpr uint32_t kBiasBytes = kBiasSize * sizeof(int4);

  static constexpr bool kUseWarpSpec = TuningConfig::kUseWarpSpec;
  struct StageStorage {
    alignas(1024) int4 a[kStageSizeA];
    alignas(LayerConfig::kUseRawWeight || LayerConfig::kUseFlatWeight ? 1024 : 128) int4 b[kStageSizeB];
    IF_HAS_STAGE_INPUT_SCALE(alignas(128) int4 as[kStageSizeAS];)
    IF_HAS_STAGE_WEIGHT_SCALE(alignas(128) int4 bs[kStageSizeBS];)
    IF_HAS_STAGE_ZERO_POINT(alignas(128) int4 bzp[kStageSizeBZP];)
    IF_HAS_UMMA_SCALE_SCRATCH(alignas(128) int4 umma_scales[kStageSizeUmmaScales];)
    // Gathered K: byte offset of each stage row's scale group row in gk_tile_dq_bs.
    IF_USE_GATHERED_K(alignas(16) uint32_t gk_scale_offsets[BlockShape::K];)
  };

  IF_HAS_CHANNEL_ZERO_POINT(alignas(128) int4 bzp_c[kChannelSizeBZP];)
  IF_HAS_CHANNEL_WEIGHT_SCALE(alignas(128) int4 bs_c[kChannelSizeBS];)
  IF_HAS_CHANNEL_WEIGHT_SCALE_2(alignas(128) int4 bs2_c[kChannelSizeBS2];)
  IF_HAS_BIAS(alignas(128) int4 bias[kBiasSize];)
  IF_HAS_CHANNEL_INPUT_SCALE(alignas(128) int4 as_c[kChannelSizeAS];)

  union alignas(1024) {
    StageStorage stages[kNumStages];
    struct {
#if defined(HUMMING_SMEM_REUSE_MODE_ID) && HUMMING_SMEM_REUSE_MODE_ID != 2
      StageStorage reduce_skip[kNumStages - (HUMMING_SMEM_REUSE_MODE_ID == 1)];
#endif
      alignas(128) int4 reduce[MAX(kWarpReduceSize, kBlockOutputSize)];
    };
  };

  IF_IS_INDEXED_GEMM(uint32_t rd_row_index[BlockShape::M];)
  IF_IS_INDEXED_GEMM(uint32_t wr_row_index[BlockShape::M];)
#if HUMMING_USE_WARP_SPEC
  IF_IS_INDEXED_GEMM(uint32_t rd_row_index_next[BlockShape::M];)
  IF_IS_INDEXED_GEMM(uint32_t wr_row_index_next[BlockShape::M];)
#endif

#if HUMMING_IS_GROUPED_GEMM || (HUMMING_USE_TMA_C && HUMMING_OUTPUT_CHUNK_ROWS > 0 && HUMMING_BLOCK_SHAPE_M % HUMMING_OUTPUT_CHUNK_ROWS != 0 && HUMMING_OUTPUT_CHUNK_ROWS < HUMMING_BLOCK_SHAPE_M)
  CUtensorMap tensor_map_buffer[1];
#endif
  IF_IS_GROUPED_GEMM(uint32_t expert_tokens[kNumExperts];)
  IF_USE_GROUPED_RASTER(uint32_t expert_m_block_offset[kNumExperts + 1];)
  IF_IS_GROUPED_GEMM(uint32_t total_m_blocks[1];)
  IF_IS_GROUPED_CONTIGUOUS_GEMM(uint32_t expert_offset[kNumExperts + 1];)
  // Gathered K, loaded once per tile: the expert's listed K rows, its E8M0 scale block,
  // and that block dequantized to 16-bit (N in each lane's natural order).
  // Gathered K, loaded once per launch: listed row counts and first M block per expert.
  IF_USE_GATHERED_K(alignas(16) uint32_t gk_counts[kNumExperts];)
  IF_USE_GATHERED_K(uint32_t gk_m_block_offset[kNumExperts + 1];)
  IF_USE_GATHERED_K(alignas(128) uint16_t gk_rows[LayerConfig::kShapeK + BlockShape::K];)
  // The tile's 16-bit scale block (scale groups of the tile's rows only).
  IF_USE_GATHERED_K(alignas(128) int4 gk_tile_dq_bs[kGatheredTileSizeBS];)

  IF_USE_MBARRIER(alignas(128) uint64_t load_mbar[kNumStages + 2];)
  IF_USE_WARP_SPEC(uint64_t math_mbar[kNumMathMbarriers];)
  IF_USE_UMMA(uint64_t umma_accumulator_ready;)
  IF_USE_UMMA(uint64_t umma_accumulator_free;)
#if HUMMING_USE_UMMA_SS
  IF_IS_INDEXED_GEMM(uint64_t umma_row_index_free[2];)
#endif
  IF_USE_UMMA(uint32_t umma_tmem_col;)
  IF_USE_UMMA(uint64_t umma_operand_ready[kNumStages];)
  IF_USE_UMMA(uint64_t umma_operand_free[MAX(kNumStages, 4)];)
  IF_USE_UMMA(uint64_t umma_weight_ready[kNumStages];)
  IF_USE_UMMA(union {
    uint64_t umma_weight_free[kNumStages];
    uint64_t umma_input_scale_ready[kNumStages];
  };)
};
