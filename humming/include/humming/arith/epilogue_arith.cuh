#pragma once

#include <humming/arith/exp_offset.cuh>
#include <humming/datatype/base_conversion.cuh>
#include <humming/datatype/dequant.cuh>
#include <humming/datatype/dtypes.cuh>
#include <humming/utils/all.cuh>

template <class Ctx>
class EpilogueArithmetic : F16Conversion<typename Ctx::ElementC> {
private:
  using MmaOpClass = typename Ctx::MmaOpClass;
  using BlockShape = typename Ctx::BlockShape;
  using WarpShape = typename Ctx::WarpShape;
  using ElementA = typename Ctx::ElementA;
  using ElementQB = typename Ctx::ElementQB;
  using ElementB = typename Ctx::ElementB;
  using ElementC = typename Ctx::ElementC;
  using ElementBS = typename Ctx::ElementBS;

  using scalar_t = typename F16Conversion<ElementC>::scalar_t;
  using scalar_t2 = typename F16Conversion<ElementC>::scalar_t2;

  static constexpr bool kUseStreamK = Ctx::kUseStreamK;
  static constexpr bool kIsF16Accum = MmaOpClass::kCTypeBits == 16;
  static constexpr bool kHasBias = Ctx::kHasBias;
  static constexpr bool kHasInputScale = Ctx::kHasInputScale;
  static constexpr bool kIsGroupInputScale = kHasInputScale && Ctx::kIsGroupInputScale;
  static constexpr bool kIsChannelInputScale = kHasInputScale && !Ctx::kIsGroupInputScale;
  static constexpr bool kHasEpilogueInputScale = kIsChannelInputScale || Ctx::kHasInputScale2;
  static constexpr bool kIsTensorInputScale = Ctx::kIsTensorInputScale || Ctx::kIsTensorInputScale2;
  static constexpr bool kIsGroupWeightScale = Ctx::kIsGroupWeightScale;
  static constexpr bool kIsBlockWeightScale = Ctx::kIsBlockWeightScale;
  static constexpr bool kIsChannelWeightScale = Ctx::kIsChannelWeightScale;
  static constexpr bool kIsChannelWeightScale2 = Ctx::kIsChannelWeightScale2;
  static constexpr bool kIsGroupOrBlockWeightScale = kIsGroupWeightScale || kIsBlockWeightScale;
  static constexpr bool kHasChannelWeightScale = Ctx::kHasChannelWeightScale;
  static constexpr bool kHasTensorWeightScale = Ctx::kHasTensorWeightScale;
  static constexpr bool kHasZeroPoint = Ctx::kHasZeroPoint;
  // An unscaled f32 dot product can exceed FP16's range even when the scaled
  // output is representable, so apply channel scales before narrowing.
  static constexpr bool kApplyChannelScaleOnF32 =
      kHasChannelWeightScale && !kIsF16Accum && std::is_same<ElementC, Float16>::value;
  static constexpr bool kUseNativeChannelScale =
      Ctx::kUseUmma && kHasChannelWeightScale && (ElementA::kBits <= 8 || kApplyChannelScaleOnF32);
  static constexpr bool kUseNativeDequantB =
      Ctx::kUseNativeDequant && kUseNativeWeightDequant<ElementQB, ElementB>;
  static constexpr bool kUseNativeDequantBS =
      kIsGroupWeightScale && !Ctx::kUseFusedE8m0Scale &&
      kNativeScaleDequantSupported<ElementBS, ElementA>;

  static constexpr uint2 kExpOffset = get_epilogue_exp_offset<
      ElementA, ElementQB, ElementB, ElementC, ElementBS, kHasZeroPoint,
      kIsF16Accum, kIsGroupInputScale,
      kIsGroupOrBlockWeightScale && !Ctx::kUseFusedE8m0Scale,
      MmaOpClass::kNativeMixed, kUseNativeDequantB, kUseNativeDequantBS>();

  static constexpr uint32_t kSizeAS = WarpShape::M / 8;
  static constexpr uint32_t kSizeBS = WarpShape::N / 4 * ElementBS::kBits / 32;
  static constexpr uint32_t kSizeDequantBS = kSizeBS * 16 / ElementBS::kBits;
  static constexpr uint32_t kSizeBias = WarpShape::N / 4 * 16 / 32;

public:
  static constexpr bool kNeedsPackedOutputTransform =
      (kExpOffset.x != 0 && !kHasTensorWeightScale && !kApplyChannelScaleOnF32) ||
      (kHasChannelWeightScale && !kUseNativeChannelScale) || kHasBias;

  CUDA_INLINE void apply_native_f32_output_scale(float &first, float &second, uint32_t row_group, uint32_t column_group) {
    float weight_scale = 1.0f;
    if constexpr (kHasTensorWeightScale) {
      weight_scale = __uint_as_float(gs);
      if constexpr (kExpOffset.x) weight_scale *= prepare_exp_scale_factor<float, kExpOffset.x>();
    }
    if constexpr (kHasEpilogueInputScale) {
      const float *scales = reinterpret_cast<const float *>(as);
      if constexpr (kIsTensorInputScale) {
        float scale = scales[0] * weight_scale;
        first *= scale;
        second *= scale;
      } else {
        // The channel loader places row r's scale in lanes 4*r through 4*r+3.
        // Two-CTA TMEM loads pair adjacent rows; one-CTA loads pair rows four apart.
        constexpr bool kAdjacentRows = Ctx::kUmmaCtaGroupSize == 2;
        float scale = scales[row_group] * weight_scale;
        uint32_t source_lane = (threadIdx.x % 4) * (kAdjacentRows ? 8 : 4);
        first *= __shfl_sync(0xffffffff, scale, source_lane);
        second *= __shfl_sync(0xffffffff, scale, source_lane + (kAdjacentRows ? 4 : 16));
      }
    }
    if constexpr (kUseNativeChannelScale) {
      // Apply channel scaling before narrowing: an FP8 dot product can exceed
      // FP16's range even when the scaled output is representable.
      const uint32_t *scales = kIsChannelWeightScale2 ? bs2 : (ElementBS::kBits == 8 ? dq_bs : bs);
      uint32_t channel = (threadIdx.x % 32) / 4;
      uint32_t packed_scale = __shfl_sync(0xffffffff, scales[column_group], channel / 2);
      float2 pair = this->num22float2(*reinterpret_cast<scalar_t2 *>(&packed_scale));
      float scale = channel % 2 == 0 ? pair.x : pair.y;
      if constexpr (kApplyChannelScaleOnF32 && kExpOffset.x && !kHasTensorWeightScale)
        scale *= prepare_exp_scale_factor<float, kExpOffset.x>();
      first *= scale;
      second *= scale;
    }
    if constexpr (kHasTensorWeightScale && !kHasEpilogueInputScale) {
      first *= weight_scale;
      second *= weight_scale;
    }
  }

  CUDA_INLINE static void apply_packed_output_exp_offset(uint32_t &value) {
    if constexpr (kExpOffset.x) {
      const scalar_t2 scale_factor = prepare_exp_scale_factor<scalar_t2, kExpOffset.x>();
      scalar_t2 &packed = *reinterpret_cast<scalar_t2 *>(&value);
      packed = mul_f162(packed, scale_factor);
    }
  }

  uint32_t as[kSizeAS];
  uint32_t bs[MAX(kSizeBS, 2)];
  uint32_t dq_bs[MAX(kSizeDequantBS, 4)];
  alignas(16) uint32_t bias[kSizeBias];
  alignas(16) uint32_t bs2[kSizeBias];
  uint32_t gs = 0;
  uint32_t _dummy;

  CUDA_INLINE
  void may_process_f32_on_smem_write(uint32_t row, uint32_t col) {
    if (kHasTensorWeightScale && row == 0 && col == 0) {
      float &gs_f32 = *reinterpret_cast<float *>(&gs);
      if constexpr (kExpOffset.x) gs_f32 *= prepare_exp_scale_factor<float, kExpOffset.x>();
      float *as_f32_ptr = reinterpret_cast<float *>(as);

      if constexpr (kHasEpilogueInputScale) {
        if constexpr (kIsTensorInputScale) {
          as_f32_ptr[0] = as_f32_ptr[0] * gs_f32;
        } else {
          PRAGMA_UNROLL
          for (uint32_t i = 0; i < kSizeAS; i++) {
            as_f32_ptr[i] = as_f32_ptr[i] * gs_f32;
          }
        }
      }
    }
  }

  CUDA_INLINE
  void may_apply_f32_on_smem_write(float2 &regs, uint32_t row, uint32_t col) {
    may_process_f32_on_smem_write(row, col);
    if constexpr (kHasEpilogueInputScale && !kIsF16Accum) {
      float *as_f32_ptr = reinterpret_cast<float *>(as);
      uint32_t as_index = kIsTensorInputScale ? 0 : row;
      regs.x = regs.x * as_f32_ptr[as_index];
      regs.y = regs.y * as_f32_ptr[as_index];
    } else if constexpr (kHasTensorWeightScale && !kIsF16Accum) {
      float &gs_f32 = *reinterpret_cast<float *>(&gs);
      regs.x = regs.x * gs_f32;
      regs.y = regs.y * gs_f32;
    }
    if constexpr (kApplyChannelScaleOnF32) {
      may_process_on_smem_write(row, col);
      const uint32_t *bs_regs = ElementBS::kBits == 8 ? dq_bs : bs;
      const scalar_t2 *cs_half2 = reinterpret_cast<const scalar_t2 *>(kIsChannelWeightScale2 ? bs2 : bs_regs);
      float2 scale = this->num22float2(cs_half2[col]);
      if constexpr (kExpOffset.x && !kHasTensorWeightScale) {
        scale.x *= prepare_exp_scale_factor<float, kExpOffset.x>();
        scale.y *= prepare_exp_scale_factor<float, kExpOffset.x>();
      }
      regs.x = regs.x * scale.x;
      regs.y = regs.y * scale.y;
    }
  };

  CUDA_INLINE
  void may_process_on_smem_write(uint32_t row, uint32_t col) {
    if (kHasTensorWeightScale && kIsF16Accum && row == 0 && col == 0) {
      scalar_t2 &gs_scalar2 = *reinterpret_cast<scalar_t2 *>(&gs);
      gs_scalar2 = this->float2num2(*reinterpret_cast<float *>(&gs));

      if constexpr (kExpOffset.x) {
        gs_scalar2 = gs_scalar2 * prepare_exp_scale_factor<scalar_t2, kExpOffset.x>();
      }
    }
    if constexpr (kHasEpilogueInputScale && kIsF16Accum) {
      if (row == 0 && col == 0) {
        scalar_t2 &gs_scalar2 = *reinterpret_cast<scalar_t2 *>(&gs);
        constexpr uint32_t kNumInputScales = kIsTensorInputScale ? 1 : kSizeAS;
        PRAGMA_UNROLL
        for (uint32_t i = 0; i < kNumInputScales; i++) {
          reinterpret_cast<scalar_t2 *>(as)[i] = this->float2num2(reinterpret_cast<float *>(as)[i]);
          if constexpr (kHasTensorWeightScale)
            reinterpret_cast<scalar_t2 *>(as)[i] = mul_f162(reinterpret_cast<scalar_t2 *>(as)[i], gs_scalar2);
        };
      };
    }

    if constexpr (kIsChannelWeightScale && ElementBS::kBits == 8) {
      if (row == 0 && col == 0) {
        PRAGMA_UNROLL
        for (uint32_t i = 0; i < CEIL_DIV(WarpShape::N, 32); i++) {
          dequant_scale<ElementBS, ElementC>(bs, dq_bs + i * 4, i);
        }

        const scalar_t2 scale_factor = prepare_exp_scale_factor<scalar_t2, kExpOffset.y>();
        scalar_t2 *dq_bs_scalar2_ptr = reinterpret_cast<scalar_t2 *>(dq_bs);

        PRAGMA_UNROLL
        for (uint32_t j = 0; j < CEIL_DIV(WarpShape::N, 8); j++) {
          dq_bs_scalar2_ptr[j] = mul_f162(dq_bs_scalar2_ptr[j], scale_factor);
        }
      };
    };
  };

  CUDA_INLINE
  void may_apply_on_smem_write(uint32_t &regs, uint32_t row, uint32_t col) {
    may_process_on_smem_write(row, col);

    auto apply_exp_offset = [&]() {
      if constexpr (!kHasTensorWeightScale && !kApplyChannelScaleOnF32) apply_packed_output_exp_offset(regs);
    };

    if constexpr (!kIsF16Accum) apply_exp_offset();

    scalar_t2 *as_half2 = reinterpret_cast<scalar_t2 *>(as);
    scalar_t2 *gs_half2 = reinterpret_cast<scalar_t2 *>(&gs);
    scalar_t2 *bs_half2 = reinterpret_cast<scalar_t2 *>(ElementBS::kBits == 8 ? dq_bs : bs);
    scalar_t2 *bias_half2 = reinterpret_cast<scalar_t2 *>(bias);
    scalar_t2 *regs_half2 = reinterpret_cast<scalar_t2 *>(&regs);
    scalar_t2 *cs_half2 = kIsChannelWeightScale2 ? reinterpret_cast<scalar_t2 *>(bs2) : bs_half2;

    if constexpr (kHasEpilogueInputScale && kIsF16Accum) {
      regs_half2[0] = mul_f162(regs_half2[0], as_half2[kIsTensorInputScale ? 0 : row]);
    } else if constexpr (kHasTensorWeightScale && kIsF16Accum) {
      regs_half2[0] = mul_f162(regs_half2[0], gs_half2[0]);
    }

    constexpr bool kApplyChannelScale = kHasChannelWeightScale && !kUseNativeChannelScale && !kApplyChannelScaleOnF32;
    if constexpr (kApplyChannelScale && kHasBias && !kIsF16Accum) {
      regs_half2[0] = fma_f162(regs_half2[0], cs_half2[col], bias_half2[col]);
    } else if constexpr (kApplyChannelScale) {
      regs_half2[0] = mul_f162(regs_half2[0], cs_half2[col]);
    } else if constexpr (kHasBias && !kIsF16Accum) {
      regs_half2[0] = add_f162(regs_half2[0], bias_half2[col]);
    };

    if constexpr (kIsF16Accum) apply_exp_offset();

    if constexpr (kIsF16Accum && kHasBias) {
      regs_half2[0] = add_f162(regs_half2[0], bias_half2[col]);
    }
  };

  template <class T = uint32_t>
  CUDA_INLINE T *regs_bs_as_ptr() {
    return reinterpret_cast<T *>(bs);
  };

  template <class T = uint32_t>
  CUDA_INLINE T *regs_as_as_ptr() {
    return reinterpret_cast<T *>(as);
  };

  template <class T = uint32_t>
  CUDA_INLINE T *regs_bias_as_ptr() {
    return reinterpret_cast<T *>(bias);
  };

  template <class T = uint32_t>
  CUDA_INLINE T *regs_bs2_as_ptr() {
    return reinterpret_cast<T *>(bs2);
  };
};
