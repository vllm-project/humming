#pragma once

#include <humming/utils/base.cuh>


CUDA_INLINE uint64_t get_mxfp4_shift_lut(uint32_t delta_scale_offset) {
  // Exact nibble-to-nibble rescaling LUTs for E2M1 weights scaled by 2^-delta
  // (delta = 1..4), matching round-to-nearest ties-away-from-zero and scrubbing
  // input negative zero (0b1000 -> 0b0000).
  if (delta_scale_offset == 1) return 0xDCBAA99054322110ULL;
  if (delta_scale_offset == 2) return 0xBAA9998032211100ULL;
  if (delta_scale_offset == 3) return 0xA999888021110000ULL;
  return 0x9988888011000000ULL;
}


__global__ void process_mxfp4_w4a8(
    const uint4 *in_ptr,
    uint4 *out_ptr,
    const uint8_t *delta_scale_offset_ptr,
    uint64_t num_groups,
    uint32_t repeat_shift) {
  uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= num_groups) return;

  uint32_t delta_scale_offset = delta_scale_offset_ptr[index >> repeat_shift];
  uint4 int4_val = in_ptr[index];
  const uint32_t *ints = reinterpret_cast<const uint32_t *>(&int4_val);
  uint32_t res[4] = {0, 0, 0, 0};

  if (delta_scale_offset == 0) {
    // Scrub E2M1 negative zero (0b1000 -> 0b0000) across all 8 nibbles in parallel.
    PRAGMA_UNROLL
    for (uint32_t j = 0; j < 4; j++) {
      uint32_t val = ints[j];
      uint32_t has_mag = ((val & 0x77777777u) + 0x77777777u) & 0x88888888u;
      res[j] = val & (0x77777777u | has_mag);
    }
  } else if (delta_scale_offset >= 5) {
    // max(|E2M1|) * 2^-5 = 6.0 / 32 = 0.1875 < 0.25: every magnitude underflows to zero.
    PRAGMA_UNROLL
    for (uint32_t j = 0; j < 4; j++) {
      uint32_t val = ints[j];
      uint32_t has_mag = ((val & 0x77777777u) + 0x77777777u) & 0x88888888u;
      res[j] = val & has_mag;
    }
  } else {
    uint64_t lut = get_mxfp4_shift_lut(delta_scale_offset);
    PRAGMA_UNROLL
    for (uint32_t j = 0; j < 4; j++) {
      uint32_t val = ints[j];
      uint32_t out = 0;
      PRAGMA_UNROLL
      for (uint32_t k = 0; k < 8; k++) {
        uint32_t nibble = (val >> (k * 4)) & 0xFu;
        uint32_t mapped = static_cast<uint32_t>((lut >> (nibble * 4)) & 0xFu);
        out |= mapped << (k * 4);
      }
      res[j] = out;
    }
  }

  out_ptr[index] = *reinterpret_cast<const uint4 *>(res);
}
