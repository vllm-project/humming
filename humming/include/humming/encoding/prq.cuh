#pragma once

#include <humming/encoding/decoder.cuh>


// PRQ seeds expand into the E2M1 codes held by the nibbles of 1664525 * seed + 1013904223.
// A lane's E2M1 word of a 16x16 fragment holds register r = (row half, K half) in
// nibbles r (even K) and r + 4 (odd K). Its K pair is byte `byte_index` of the LCG
// word of the seed of register r, so the bytes are gathered and their nibbles split.
CUDA_INLINE uint32_t prq_fragment_word(const uint32_t (&seeds)[4], uint32_t byte_index) {
  uint32_t words[4];
  PRAGMA_UNROLL
  for (uint32_t r = 0; r < 4; r++)
    words[r] = seeds[r] * 1664525u + 1013904223u;
  uint32_t selector = byte_index | (byte_index + 4) << 4;
  uint32_t pairs = __byte_perm(__byte_perm(words[0], words[1], selector), __byte_perm(words[2], words[3], selector), 0x5410);
  uint32_t even = pairs & 0x0F0F0F0Fu;
  uint32_t odd = (pairs >> 4) & 0x0F0F0F0Fu;
  even = (even | even >> 4) & 0x00FF00FFu;
  odd = (odd | odd >> 4) & 0x00FF00FFu;
  return __byte_perm(even, odd, 0x6420);
}


// Expand the seeds of kNumFragments fragments, loaded as consecutive kSeedBits-bit fields,
// into E2M1 words. PRQ2 (16-bit seeds) lanes take byte lane % 4 of every word; PRQ3
// (12-bit seeds, 16-bit words) lanes load only the seeds of their K pair half and take
// byte lane % 2.
template <uint32_t kSeedBits, uint32_t kNumFragments>
CUDA_INLINE void prq_expand(const uint32_t *fields, uint32_t *words, uint32_t lane_id) {
  static_assert(kSeedBits == 16 || kSeedBits == 12);
  constexpr uint32_t kMask = (1u << kSeedBits) - 1;
  uint32_t byte_index = kSeedBits == 16 ? lane_id % 4 : lane_id % 2;
  PRAGMA_UNROLL
  for (uint32_t f = 0; f < kNumFragments; f++) {
    uint32_t seeds[4];
    PRAGMA_UNROLL
    for (uint32_t r = 0; r < 4; r++) {
      uint32_t bit = (f * 4 + r) * kSeedBits;
      uint32_t word = bit / 32;
      uint32_t shift = bit % 32;
      uint32_t value = shift + kSeedBits <= 32 ? fields[word] >> shift : __funnelshift_r(fields[word], fields[word + 1], shift);
      seeds[r] = value & kMask;
    }
    words[f] = prq_fragment_word(seeds, byte_index);
  }
}


// The quad of lane g * 4 + t shares the seeds of rows g and g + 8 (4 * kSlotBytes per g);
// PRQ3 lanes load only those of their K pair half t / 2.
template <uint32_t kSeedBits>
struct PrqDecoder {
  static constexpr uint32_t kStorageBits = kSeedBits == 16 ? 2 : 3;
  static constexpr uint32_t kSlotBytes = kStorageBits * 4;
  static constexpr uint32_t kLaneBytes = kSeedBits == 16 ? 4 * kSlotBytes : 2 * kSlotBytes;

  CUDA_INLINE static uint32_t lane_byte_offset(uint32_t lane_id) {
    uint32_t offset = lane_id / 4 * 4 * kSlotBytes;
    if constexpr (kSeedBits == 12) offset += lane_id % 4 / 2 * kLaneBytes;
    return offset;
  }

  template <uint32_t kNumWords>
  CUDA_INLINE static void decode(const uint32_t *units, uint32_t *words, uint32_t lane_id) {
    prq_expand<kSeedBits, kNumWords>(units, words, lane_id);
  }
};


template <>
struct WeightDecoder<WeightEncoding::PRQ2> : PrqDecoder<16> {};

template <>
struct WeightDecoder<WeightEncoding::PRQ3> : PrqDecoder<12> {};
