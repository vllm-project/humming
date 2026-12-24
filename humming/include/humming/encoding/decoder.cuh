#pragma once

#include <humming/utils/all.cuh>


// A WeightDecoder expands the stored units of a weight encoding (LayerConfig::kWeightEncoding)
// into the register words that the plain ElementQB weight path loads, so dequantization,
// weight scales and MMA selection are unchanged. Each 64 N x 16 K weight block stores
// kStorageBits * 128 bytes; a lane loads kLaneBytes at lane_byte_offset(lane_id) of its block.
// A lane's bytes are fragment-major, so a warp that covers half of a block's N loads half of
// them, and decode<kNumWords>(units, words, lane_id) writes the words of those fragments.
template <WeightEncoding kEncoding>
struct WeightDecoder;


#include <humming/encoding/prq.cuh>
