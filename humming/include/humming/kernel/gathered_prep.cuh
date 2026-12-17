#pragma once

#include <cuda_bf16.h>
#include <humming/utils/base.cuh>

// Gathered-K GEMM inputs from a grouped-contiguous GEMM1 output (pre-activation, BF16),
// with ReLU^2 (fmaxf(x, 0)^2 in fp32, rounded to BF16) applied. Per expert e it writes:
//   rows[e, :]   ascending K indices (16-bit) where any of the expert's rows is nonzero,
//                pair-aligned (a 32-row scale group with an odd number of listed rows
//                repeats its last one, with input 0; ComputeConfig.use_gathered_pair_aligned)
//                and padded with the last listed row (0 if none) to a whole K block
//   counts[e]    number of listed rows
//   compact[r,:] the listed columns of row r, zero past the listed ones
// Columns of `compact` past the padded length are not written (the GEMM never reads them).
//
// kRowSplit CTAs share each expert's rows (routing is skewed). With kCoop each input row is
// read once for the expert's channel union (CTAs combine theirs through `workspace`, left
// zero by every launch) instead of by every CTA of the expert.

namespace gathered_prep {

constexpr uint32_t kChannelsPerThread = 16; // two uint4 of BF16
constexpr uint32_t kRowSplit = 8;
constexpr uint32_t kMaskBatch = 4;

template <uint32_t kShapeK>
CUDA_INLINE void load_relu2(const __nv_bfloat16 *inputs, int64_t r, uint32_t tid, __nv_bfloat16 (&values)[16]) {
  const uint4 *source = reinterpret_cast<const uint4 *>(inputs + r * kShapeK + tid * kChannelsPerThread);
  *reinterpret_cast<uint4 *>(&values[0]) = source[0];
  *reinterpret_cast<uint4 *>(&values[8]) = source[1];
  PRAGMA_UNROLL
  for (uint32_t i = 0; i < 16; ++i) {
    const float positive = fmaxf(__bfloat162float(values[i]), 0.f);
    values[i] = __float2bfloat16(positive * positive);
  }
}

// Bit i set where channel 16 * tid + i of row r is nonzero after ReLU^2.
template <uint32_t kShapeK>
CUDA_INLINE uint32_t nonzero_channels(const __nv_bfloat16 *inputs, int64_t r, uint32_t tid) {
  __nv_bfloat16 values[16];
  load_relu2<kShapeK>(inputs, r, tid, values);
  uint32_t mask = 0;
  PRAGMA_UNROLL
  for (uint32_t i = 0; i < 16; ++i)
    if (__bfloat16_as_ushort(values[i]) & 0x7fffu) mask |= 1u << i;
  return mask;
}

template <uint32_t kNumThreads>
CUDA_INLINE void store_staged(const uint16_t *staged, void *destination, int32_t padded, uint32_t tid) {
  const uint4 *source = reinterpret_cast<const uint4 *>(staged);
  uint4 *target = reinterpret_cast<uint4 *>(destination);
  for (int32_t j = tid; j < padded / 8; j += kNumThreads)
    target[j] = source[j];
}

} // namespace gathered_prep

template <uint32_t kShapeK, bool kCoop>
__global__ void __launch_bounds__(kShapeK / 16) gathered_prep_kernel(
    const __nv_bfloat16 *__restrict__ inputs, const int64_t *__restrict__ offsets, int32_t block_k,
    uint16_t *__restrict__ rows, int32_t *__restrict__ counts, __nv_bfloat16 *__restrict__ compact,
    uint32_t *workspace, int32_t num_experts) {
  using namespace gathered_prep;
  constexpr uint32_t kNumThreads = kShapeK / kChannelsPerThread;
  static_assert(kNumThreads % 32 == 0 && kNumThreads <= 1024);
  // Programmatic dependent launch: wait for GEMM1. The gathered GEMM may launch once every
  // CTA has its channel union; earlier, its CTAs would take SM slots this grid still needs.
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const uint32_t e = blockIdx.x, split = blockIdx.y, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int64_t r0 = offsets[e], r1 = offsets[e + 1];
  __shared__ int32_t warp_totals[kNumThreads / 32];
  __shared__ alignas(16) uint16_t staged[kShapeK];

  uint32_t mask = 0;
  if constexpr (!kCoop) {
    if (split > 0 && r0 + split >= r1) return; // no rows of its own (uniform per CTA)
    for (int64_t r = r0; r < r1; r += kMaskBatch) {
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < kMaskBatch; ++i)
        if (r + i < r1) mask |= nonzero_channels<kShapeK>(inputs, r + i, tid);
    }
    asm volatile("griddepcontrol.launch_dependents;");
  } else {
    // The expert's CTAs OR their own rows' channels into masks[e] and count in arrivals[e],
    // then wait until all have arrived (co-resident: kRowSplit * E small CTAs, and dependents
    // launch only once every CTA passed the wait). The last to leave re-zeroes the workspace.
    __shared__ bool is_last;
    uint32_t *masks = workspace + (int64_t)e * (kShapeK / 32);
    uint32_t *arrivals = workspace + (int64_t)num_experts * (kShapeK / 32);
    uint32_t *departures = arrivals + num_experts;
    const uint32_t ctas = r1 - r0 >= kRowSplit ? kRowSplit : (r1 > r0 ? (uint32_t)(r1 - r0) : 1);
    if (split >= ctas) {
      asm volatile("griddepcontrol.launch_dependents;");
      return;
    }
    for (int64_t r = r0 + split; r < r1; r += kRowSplit * kMaskBatch) {
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < kMaskBatch; ++i)
        if (r + i * kRowSplit < r1) mask |= nonzero_channels<kShapeK>(inputs, r + i * kRowSplit, tid);
    }
    const uint32_t word = mask | (__shfl_down_sync(0xffffffffu, mask, 1) << 16);
    if (tid % 2 == 0 && word) atomicOr(masks + tid / 2, word);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      atomicAdd(arrivals + e, 1);
      while (*reinterpret_cast<volatile uint32_t *>(arrivals + e) < ctas)
        __nanosleep(64);
    }
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
    __threadfence();
    mask = (__ldcg(masks + tid / 2) >> (16 * (tid % 2))) & 0xffffu;
    __syncthreads();
    if (tid == 0) is_last = atomicAdd(departures + e, 1) == ctas - 1;
    __syncthreads();
    if (is_last) {
      if (tid % 2 == 0) masks[tid / 2] = 0;
      if (tid == 0) arrivals[e] = departures[e] = 0;
    }
  }

  // Pair alignment: thread pairs (2g, 2g + 1) own 32-row group g; the odd one adds the repeat.
  const int32_t listed = __popc(mask);
  const int32_t partner = __shfl_xor_sync(0xffffffffu, listed, 1);
  const int32_t last = mask ? tid * kChannelsPerThread + 31 - __clz(mask) : -1;
  const int32_t partner_last = __shfl_xor_sync(0xffffffffu, last, 1);
  const bool pad = (tid & 1) && ((listed + partner) & 1);
  const uint16_t pad_row = last >= 0 ? last : partner_last;
  const int32_t own = listed + pad;

  // Exclusive prefix of the per-thread counts gives each thread's first slot.
  int32_t inclusive = own;
  PRAGMA_UNROLL
  for (uint32_t d = 1; d < 32; d <<= 1) {
    const int32_t y = __shfl_up_sync(0xffffffffu, inclusive, d);
    if (lane >= d) inclusive += y;
  }
  if (lane == 31) warp_totals[warp] = inclusive;
  __syncthreads();
  int32_t first = inclusive - own, count = 0;
  PRAGMA_UNROLL
  for (uint32_t w = 0; w < kNumThreads / 32; ++w) {
    if (w < warp) first += warp_totals[w];
    count += warp_totals[w];
  }
  const int32_t padded = max(1, (count + block_k - 1) / block_k) * block_k;

  if (split == 0) {
    if (tid == 0) counts[e] = count;
    if (r1 <= r0) return;
    int32_t slot = first;
    for (uint32_t m = mask; m; m &= m - 1)
      staged[slot++] = tid * kChannelsPerThread + __ffs(m) - 1;
    if (pad) staged[slot++] = pad_row;
    __syncthreads();
    const uint16_t last_row = count ? staged[count - 1] : 0;
    for (int32_t j = count + tid; j < padded; j += kNumThreads)
      staged[j] = last_row;
    __syncthreads();
    store_staged<kNumThreads>(staged, rows + (int64_t)e * kShapeK, padded, tid);
  }
  for (int64_t r = r0 + split; r < r1; r += kRowSplit) {
    __nv_bfloat16 values[16];
    load_relu2<kShapeK>(inputs, r, tid, values);
    __syncthreads();
    if (r == r0 + split)
      for (int32_t j = count + tid; j < padded; j += kNumThreads)
        staged[j] = 0;
    int32_t slot = first;
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < 16; ++i)
      if (mask & (1u << i)) staged[slot++] = __bfloat16_as_ushort(values[i]);
    if (pad) staged[slot++] = 0;
    __syncthreads();
    store_staged<kNumThreads>(staged, compact + r * kShapeK, padded, tid);
  }
}
