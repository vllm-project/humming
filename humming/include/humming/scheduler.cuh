#pragma once

#include <humming/utils/all.cuh>

// A Stream-K tail of at most 1/divisor of a wave joins the previous wave.
__host__ __device__ constexpr uint32_t stream_k_merge_divisor(uint32_t sm_version, bool use_tma_c) {
  if (sm_version == 89 && !use_tma_c) return 2;
  if (sm_version >= 100 && sm_version < 110 && use_tma_c) return 1;
  return 10;
}

template <class Ctx>
class Scheduler {
private:
  using ProblemShape = typename Ctx::ProblemShape;
  using BlockShape = typename Ctx::BlockShape;
  using PadShape = typename Ctx::PadShape;

  static constexpr bool kUseCpAsync = Ctx::kUseCpAsync;
  static constexpr bool kUseWarpSpec = Ctx::kUseWarpSpec;
  static constexpr bool kUseStreamK = Ctx::kUseStreamK;
  static constexpr bool kIsDenseGemm = Ctx::kIsDenseGemm;
  static constexpr bool kIsIndexedGemm = Ctx::kIsIndexedGemm;
  static constexpr bool kIsGroupedGemm = Ctx::kIsGroupedGemm;
  static constexpr bool kIsGroupedContiguousGemm = Ctx::kIsGroupedContiguousGemm;
  static constexpr uint32_t kNumExperts = Ctx::kNumExperts;
  static constexpr uint32_t kNumThreads = Ctx::kNumThreads;
  static constexpr uint32_t kNumMathThreads = Ctx::kNumMathThreads;
  static constexpr uint32_t kNumLoadThreads = Ctx::kNumLoadThreads;
  // Multicast shares A; cooperative UMMA loads distinct halves of A.
  // Both group adjacent output tiles along N.
  static constexpr uint32_t kNumCtasDimN = Ctx::kMultiCastSizeA * Ctx::kUmmaCtaGroupSize;
  static constexpr uint32_t kNumCtasDimM = Ctx::kMultiCastSizeB;
  static constexpr uint32_t kCtaGroupSize = kNumCtasDimN * kNumCtasDimM;

  static constexpr uint32_t kInputScaleGroupSize = Ctx::kInputScaleGroupSize > 0 ? Ctx::kInputScaleGroupSize : 1;
  static constexpr uint32_t kWeightScaleGroupSize = Ctx::kWeightScaleGroupSize > 0 ? Ctx::kWeightScaleGroupSize : 1;
  static constexpr uint32_t kMaxGroupSize = MAX(kInputScaleGroupSize, kWeightScaleGroupSize);

  static constexpr bool kUseBlockScaledMma = Ctx::kUseBlockScaledMma;
  static constexpr uint32_t kAsBlocksPerWord = kUseBlockScaledMma ? MAX(1u, 4 * kInputScaleGroupSize / BlockShape::K) : 1;

  static constexpr uint32_t N_BLOCKS = CEIL_DIV(ProblemShape::N - PadShape::N, BlockShape::N * kNumCtasDimN);
  static constexpr uint32_t K_BLOCKS = Ctx::kNumKBlocks;
  static constexpr uint32_t kStreamKBlockAlignment = MAX(1u, MAX(kMaxGroupSize / BlockShape::K, kAsBlocksPerWord));
  // Pad the scheduling space so every output tile starts at a complete input-scale word.
  // The padding contributes no MMA iterations.
  static constexpr uint32_t kStreamKBlocks = CEIL_DIV(K_BLOCKS, kStreamKBlockAlignment) * kStreamKBlockAlignment;

  static constexpr uint32_t kRasterGroupM = Ctx::kRasterGroupM;
  static constexpr bool kUseGroupedRaster = kIsGroupedGemm && kRasterGroupM > 1;

  static constexpr uint32_t kRowsPerThread = CEIL_DIV(BlockShape::M, kNumLoadThreads);
  uint32_t row_ids[kRowsPerThread];

  uint32_t m_blocks;
  uint32_t mn_blocks;
  uint32_t mnk_blocks;

  uint32_t streamk_mnk_total_iters;
  uint32_t streamk_mnk_iters;
  uint32_t streamk_mnk_next_index;
  uint32_t dp_mn_total_iters;
  uint32_t dp_mn_iters;
  uint32_t dp_mn_next_index;

  // Gathered K with stream-K: every tile's listed rows are split into
  // gathered_num_slices K ranges, one (tile, slice) work item per CTA.
  static constexpr bool kUseGatheredSplitK = Ctx::kUseGatheredK && kUseStreamK;
  static constexpr uint32_t kMaxGatheredSlices = 8;
  uint32_t gathered_num_slices = 1;
  uint32_t gathered_num_items = 0;
  uint32_t gathered_next_item = 0;
  uint32_t preloaded_rows_expert = 0xffffffffu;
  // Gathered K: the first tile's whole scale block, copied before the PDL wait.
  bool preloaded_scales = false;

public:
  Ctx &ctx;

  uint32_t m_block_id;
  uint32_t n_block_id;
  uint32_t k_block_id;
  uint32_t old_m_block_id = 0;

  // for stream-k
  uint32_t slice_iters;
  uint32_t slice_count = 1;
  uint32_t slice_id = 0;
  uint32_t locks_offset = 0;

  // for tma multi-cast
  uint32_t cluster_rank = blockIdx.x % kCtaGroupSize;

  // for moe gemm (indexed gemm or grouped gemm)
  uint32_t old_expert_id = (1 << 30);
  uint32_t expert_id = 0;

  // for grouped gemm
  uint32_t current_shape_m;
  uint32_t expert_max_num_tokens;
  uint32_t m_block_in_expert = 0;
  uint32_t current_expert_num_tokens = 0;
  uint32_t current_expert_m_blocks = 0;
  uint32_t m_offset = 0;

  CUDA_INLINE
  Scheduler(Ctx &ctx) : ctx(ctx) {

    current_shape_m = ctx.params.shape_m;
    if constexpr (kIsGroupedGemm) expert_max_num_tokens = ctx.params.shape_m / kNumExperts;
    calc_m_blocks();
    if constexpr (kIsGroupedGemm) {
      current_expert_num_tokens = ctx.smem.expert_tokens[0];
      current_expert_m_blocks = CEIL_DIV(current_expert_num_tokens, BlockShape::M);
    }
    mn_blocks = m_blocks * N_BLOCKS;
    mnk_blocks = mn_blocks * kStreamKBlocks;
    if constexpr (Ctx::kUseGatheredK) load_gathered_counts_and_first_rows();
    uint32_t kNumCtaGroups = gridDim.x / kCtaGroupSize;

    if constexpr (kUseGatheredSplitK) {
      // Split only when tiles are scarce, and never below one K block per slice
      // for any expert that has tiles.
      const uint32_t lane = threadIdx.x % 32;
      uint32_t min_k_blocks = kMaxGatheredSlices;
      for (uint32_t expert = lane; expert < kNumExperts; expert += 32) {
        if (ctx.smem.expert_tokens[expert]) {
          const uint32_t k_blocks = MAX(1u, CEIL_DIV(ctx.smem.gk_counts[expert], BlockShape::K));
          min_k_blocks = MIN(min_k_blocks, k_blocks);
        }
      }
      min_k_blocks = __reduce_min_sync(0xffffffff, min_k_blocks);
      if (mn_blocks) gathered_num_slices = MAX(1u, MIN(gridDim.x / mn_blocks, min_k_blocks));
      gathered_num_items = mn_blocks * gathered_num_slices;
      gathered_next_item = blockIdx.x;
      dp_mn_iters = 0;
    } else if constexpr (kUseStreamK) {
      uint32_t streamk_mn_blocks = mn_blocks;
      if (mn_blocks > kNumCtaGroups) {
        streamk_mn_blocks = mn_blocks % kNumCtaGroups;
        constexpr uint32_t kMergeDivisor = stream_k_merge_divisor(Ctx::kSmVersion, Ctx::kUseTmaC);
        if (streamk_mn_blocks && streamk_mn_blocks * kMergeDivisor <= kNumCtaGroups) streamk_mn_blocks += kNumCtaGroups;
      }

      dp_mn_iters = (mn_blocks - streamk_mn_blocks) / kNumCtaGroups;

      uint32_t streamk_mnk_blocks = streamk_mn_blocks * kStreamKBlocks;

      streamk_mnk_total_iters = CEIL_DIV(streamk_mnk_blocks, kNumCtaGroups);

      // A tile can start in the last iteration of a CTA's work interval.
      // Include that partial first slice when bounding the total slice count.
      constexpr uint32_t kMaxSlices = 10;
      constexpr uint32_t kMinSliceIters = MAX(MIN(kStreamKBlocks, 2u), CEIL_DIV(kStreamKBlocks - 1, kMaxSlices - 1));
      streamk_mnk_total_iters = MAX(streamk_mnk_total_iters, kMinSliceIters);

      if constexpr (kStreamKBlockAlignment > 1) {
        streamk_mnk_total_iters = kStreamKBlockAlignment * CEIL_DIV(streamk_mnk_total_iters, kStreamKBlockAlignment);
      }

      streamk_mnk_next_index = kNumCtaGroups * dp_mn_iters * kStreamKBlocks + streamk_mnk_total_iters * (blockIdx.x / kCtaGroupSize);

      if (streamk_mnk_next_index >= mnk_blocks) {
        streamk_mnk_iters = 0;
      } else {
        streamk_mnk_iters = mnk_blocks - streamk_mnk_next_index;
        if (streamk_mnk_iters > streamk_mnk_total_iters) streamk_mnk_iters = streamk_mnk_total_iters;
      };
    } else {
      dp_mn_next_index = blockIdx.x / kCtaGroupSize;
      dp_mn_iters = dp_mn_next_index < mn_blocks;
    }

    dp_mn_total_iters = dp_mn_iters;
    if constexpr (kUseStreamK) {
      if (dp_mn_iters) dp_mn_next_index = blockIdx.x / kCtaGroupSize;
    }
  };

  CUDA_INLINE
  void calc_m_blocks() {
    if constexpr (kIsDenseGemm) {
      m_blocks = CEIL_DIV(ctx.params.shape_m, BlockShape::M * kNumCtasDimM);
    } else if constexpr (kIsIndexedGemm) {
      uint32_t padded_shape_m = ctx.params.num_tokens_padded_ptr[0];
      m_blocks = CEIL_DIV(padded_shape_m, BlockShape::M * kNumCtasDimM);
    } else if constexpr (kIsGroupedGemm) {
      auto &expert_layout = ctx.params.expert_layout_ptr;
      if constexpr (kIsGroupedContiguousGemm) {
        if (ctx.params.use_int64_expert_layout)
          legacy_load_2d<kUseCpAsync, kNumExperts + 1, kNumThreads, 2, 1>(expert_layout, ctx.smem.expert_offset);
        else
          legacy_load_2d<kUseCpAsync, kNumExperts + 1, kNumThreads, 1, 1>(expert_layout, ctx.smem.expert_offset);
      } else {
        if (ctx.params.use_int64_expert_layout)
          legacy_load_2d<kUseCpAsync, kNumExperts, kNumThreads, 2, 1>(expert_layout, ctx.smem.expert_tokens);
        else
          legacy_load_2d<kUseCpAsync, kNumExperts, kNumThreads, 1, 1>(expert_layout, ctx.smem.expert_tokens);
      }
      if constexpr (kUseCpAsync) cp_async_commit_group();
      if constexpr (kUseCpAsync) cp_async_wait_group<0>();
      __syncthreads();

      if constexpr (kUseGroupedRaster) {
        // Build the per-expert prefix of M tiles for a persistent, flat
        // grouped raster. Each warp lane owns one expert per 32-expert chunk.
        if (threadIdx.x < 32) {
          const uint32_t lane = threadIdx.x;
          uint32_t carry = 0;
          for (uint32_t base = 0; base < kNumExperts; base += 32) {
            const uint32_t expert = base + lane;
            uint32_t tokens = 0;
            if (expert < kNumExperts) {
              if constexpr (kIsGroupedContiguousGemm) {
                const uint32_t next_offset = ctx.smem.expert_offset[expert + 1];
                tokens = next_offset - ctx.smem.expert_offset[expert];
                ctx.smem.expert_tokens[expert] = tokens;
              } else {
                tokens = ctx.smem.expert_tokens[expert];
              }
            }
            uint32_t blocks = CEIL_DIV(tokens, BlockShape::M);
            PRAGMA_UNROLL
            for (uint32_t delta = 1; delta < 32; delta <<= 1) {
              const uint32_t previous = __shfl_up_sync(0xffffffff, blocks, delta);
              if (lane >= delta) blocks += previous;
            }
            if (expert < kNumExperts)
              ctx.smem.expert_m_block_offset[expert + 1] = carry + blocks;
            carry += __shfl_sync(0xffffffff, blocks, 31);
          }
          if (lane == 0) {
            ctx.smem.expert_m_block_offset[0] = 0;
            ctx.smem.total_m_blocks[0] = carry;
          }
        }
      } else if (threadIdx.x < 32) {
        uint32_t tmp_m_blocks = 0;
        PRAGMA_UNROLL
        for (uint32_t i = 0; i < CEIL_DIV(kNumExperts, 32); i++) {
          uint32_t index = 32 * i + threadIdx.x;
          if (index < kNumExperts) {
            uint32_t expert_tokens;
            if constexpr (kIsGroupedContiguousGemm) {
              uint32_t next_offset = ctx.smem.expert_offset[index + 1];
              expert_tokens = next_offset - ctx.smem.expert_offset[index];
              ctx.smem.expert_tokens[index] = expert_tokens;
            } else {
              expert_tokens = ctx.smem.expert_tokens[index];
            }
            tmp_m_blocks += CEIL_DIV(expert_tokens, BlockShape::M);
          }
        }

        m_blocks = warp_reduce_add(tmp_m_blocks);
        if (threadIdx.x == 0) ctx.smem.total_m_blocks[0] = m_blocks;

        if constexpr (Ctx::kUseGatheredK) {
          // First M block of each expert, for looking up a tile's expert directly.
          __syncwarp();
          const uint32_t lane = threadIdx.x;
          uint32_t carry = 0;
          for (uint32_t base = 0; base < kNumExperts; base += 32) {
            const uint32_t expert = base + lane;
            uint32_t blocks = expert < kNumExperts ? CEIL_DIV(ctx.smem.expert_tokens[expert], BlockShape::M) : 0;
            PRAGMA_UNROLL
            for (uint32_t delta = 1; delta < 32; delta <<= 1) {
              const uint32_t previous = __shfl_up_sync(0xffffffff, blocks, delta);
              if (lane >= delta) blocks += previous;
            }
            if (expert < kNumExperts) ctx.smem.gk_m_block_offset[expert + 1] = carry + blocks;
            carry += __shfl_sync(0xffffffff, blocks, 31);
          }
          if (lane == 0) ctx.smem.gk_m_block_offset[0] = 0;
        }
      }

      __syncthreads();
      m_blocks = ctx.smem.total_m_blocks[0];
    }
  }

  // Gathered K: row counts and lists come from the preceding launch, so they load
  // after the expert layout (which overlaps that launch's tail). The first tile's
  // whole row list loads together with the counts, in one round trip.
  CUDA_INLINE
  void load_gathered_counts_and_first_rows() {
    // The first tile's (expert, N block) follow from the expert layout alone, and scales
    // are weights: its scale block copies while the preceding launch finishes.
    if constexpr (!kUseGatheredSplitK && !Ctx::kUseWarpSpec) {
      if (blockIdx.x < mn_blocks) {
        uint32_t m_id, n_id;
        map_mn_block(blockIdx.x, m_id, n_id);
        prefetch_gathered_scales(find_m_block_expert(ctx.smem.gk_m_block_offset, m_id), n_id);
        preloaded_scales = true;
      }
    }
    if constexpr (Ctx::kUsePdl) griddepcontrol_wait();
    legacy_load_2d<kUseCpAsync, kNumExperts, kNumThreads, 1, 1>(ctx.params.expert_ids_ptr, ctx.smem.gk_counts);
    if constexpr (!kUseGatheredSplitK) {
      if (blockIdx.x < mn_blocks) {
        uint32_t m_id, n_id;
        map_mn_block(blockIdx.x, m_id, n_id);
        preloaded_rows_expert = find_m_block_expert(ctx.smem.gk_m_block_offset, m_id);
        const uint16_t *expert_rows = reinterpret_cast<const uint16_t *>(ctx.params.sorted_ids_ptr) + preloaded_rows_expert * ProblemShape::K;
        const int4 *source = reinterpret_cast<const int4 *>(expert_rows);
        int4 *destination = reinterpret_cast<int4 *>(ctx.smem.gk_rows);
        for (uint32_t i = threadIdx.x; i < ProblemShape::K / 8; i += kNumThreads)
          legacy_load<kUseCpAsync>(source + i, destination + i);
      }
    }
    cp_async_commit_group();
    cp_async_wait_group<0>();
    __syncthreads();
  }

  // Every scale group of an (expert, N block)'s 16-bit scale block (cp.async, uncommitted).
  CUDA_INLINE
  void prefetch_gathered_scales(uint32_t expert, uint32_t n_block) {
    using ElementBS = typename Ctx::ElementBS;
    static_assert(ElementBS::kBits == 16 && kUseCpAsync);
    constexpr uint32_t kRowInt4s = BlockShape::N * ElementBS::kBits / 128;
    constexpr uint32_t kGmemStride = ProblemShape::N * ElementBS::kBits / 128;
    constexpr uint32_t kGroups = ProblemShape::K / Ctx::kWeightScaleGroupSize;
    const int4 *source = reinterpret_cast<const int4 *>(ctx.params.bs) + expert * kGmemStride * kGroups + n_block * kRowInt4s;
    for (uint32_t i = threadIdx.x; i < kGroups * kRowInt4s; i += kNumThreads)
      legacy_load<kUseCpAsync>(source + i / kRowInt4s * kGmemStride + i % kRowInt4s, ctx.smem.gk_tile_dq_bs + i);
  }

  // Gathered K: true once, for the first tile, when its whole scale block is already in SMEM.
  CUDA_INLINE
  bool take_preloaded_scales() {
    const bool is_preloaded = preloaded_scales;
    preloaded_scales = false;
    return is_preloaded;
  }

  // Gathered K: true once, for the first tile, when its whole row list is already in SMEM.
  CUDA_INLINE
  bool take_preloaded_rows() {
    const bool is_preloaded = preloaded_rows_expert == expert_id;
    preloaded_rows_expert = 0xffffffffu;
    return is_preloaded;
  }

  // The last expert whose first M block is at or before m_id (empty experts share
  // their successor's offset, so the search skips them).
  CUDA_INLINE
  static uint32_t find_m_block_expert(const uint32_t *expert_m_block_offset, uint32_t m_id) {
    uint32_t lower = 0;
    uint32_t upper = kNumExperts;
    PRAGMA_UNROLL
    for (uint32_t step = 0; step < constexpr_log2(2 * kNumExperts - 1); ++step) {
      const uint32_t middle = (lower + upper) >> 1;
      if (m_id >= expert_m_block_offset[middle])
        lower = middle;
      else
        upper = middle;
    }
    return lower;
  }

  CUDA_INLINE
  void map_mn_block(uint32_t mn_index, uint32_t &m_id, uint32_t &n_id) {
    if constexpr (kRasterGroupM <= 1) {
      m_id = mn_index / N_BLOCKS;
      n_id = mn_index % N_BLOCKS;
    } else {
      const uint32_t blocks_per_group = kRasterGroupM * N_BLOCKS;
      const uint32_t group_id = mn_index / blocks_per_group;
      const uint32_t first_m = group_id * kRasterGroupM;
      const uint32_t group_m = MIN(m_blocks - first_m, kRasterGroupM);
      const uint32_t idx_in_group = mn_index - group_id * blocks_per_group;
      m_id = first_m + idx_in_group % group_m;
      n_id = idx_in_group / group_m;
    }
  }

  CUDA_INLINE
  bool get_next_gathered_split_block() {
    if (gathered_next_item >= gathered_num_items) return false;
    const uint32_t mn_index = gathered_next_item / gathered_num_slices;
    slice_id = gathered_next_item % gathered_num_slices;
    slice_count = gathered_num_slices;
    gathered_next_item += gridDim.x;

    map_mn_block(mn_index, m_block_id, n_block_id);
    fetch_moe_group_block();
    get_gathered_slice_range(expert_id, slice_id, slice_count, k_block_id, slice_iters);
    locks_offset = mn_index;
    return true;
  }

  // Slices of a tile take near-equal K block ranges of its expert's row list.
  CUDA_INLINE
  void get_gathered_slice_range(uint32_t expert, uint32_t slice, uint32_t num_slices, uint32_t &first_block, uint32_t &num_blocks) {
    const uint32_t k_blocks = MAX(1u, CEIL_DIV(ctx.smem.gk_counts[expert], BlockShape::K));
    first_block = slice * k_blocks / num_slices;
    num_blocks = (slice + 1) * k_blocks / num_slices - first_block;
  }

  template <bool kDeferMoeIndexFetch = false>
  CUDA_INLINE
  bool get_next_block() {
    if constexpr (kUseGatheredSplitK) return get_next_gathered_split_block();
    bool has_next_block = false;
    // Derive the non-Stream-K predicate from the index. Updating a cached predicate
    // inside this branch can make ptxas mispredicate the current tile's TMA coordinates.
    if (kUseStreamK ? dp_mn_iters != 0 : dp_mn_next_index < mn_blocks) {
      slice_iters = K_BLOCKS;

      map_mn_block(dp_mn_next_index, m_block_id, n_block_id);

      if constexpr (kNumCtasDimM > 1) {
        m_block_id = m_block_id * kNumCtasDimM + cluster_rank;
      } else if constexpr (kNumCtasDimN > 1) {
        n_block_id = n_block_id * kNumCtasDimN + cluster_rank;
      }
      k_block_id = 0;
      dp_mn_next_index += gridDim.x / kCtaGroupSize;
      if constexpr (kUseStreamK) dp_mn_iters--;
      has_next_block = true;
    } else if constexpr (kUseStreamK) {
      has_next_block = get_streamk_next_block();
    }

    if constexpr (kIsIndexedGemm) {
      if (has_next_block) {
        expert_id = ctx.params.expert_ids_ptr[m_block_id];
        if constexpr (!kDeferMoeIndexFetch) fetch_moe_index_block();
      }
    }
    if constexpr (kIsGroupedGemm) {
      if (has_next_block) fetch_moe_group_block();
    }
    if constexpr (Ctx::kUseGatheredK) {
      // Only the listed K rows are read; a tile without rows still runs one zero block.
      if (has_next_block) slice_iters = MAX(1u, CEIL_DIV(ctx.smem.gk_counts[expert_id], BlockShape::K));
    }

    return has_next_block;
  };

  CUDA_INLINE
  bool get_streamk_next_block() {
    if (!streamk_mnk_iters) return false;
    uint32_t streamk_mn_index = streamk_mnk_next_index / kStreamKBlocks;

    map_mn_block(streamk_mn_index, m_block_id, n_block_id);
    if constexpr (kNumCtasDimM > 1) {
      m_block_id = m_block_id * kNumCtasDimM + cluster_rank;
    } else if constexpr (kNumCtasDimN > 1) {
      n_block_id = n_block_id * kNumCtasDimN + cluster_rank;
    }
    k_block_id = streamk_mnk_next_index - streamk_mn_index * kStreamKBlocks;

    uint32_t scheduled_iters = MIN(kStreamKBlocks - k_block_id, streamk_mnk_iters);
    slice_iters = MIN(K_BLOCKS - k_block_id, scheduled_iters);

    streamk_mnk_iters -= scheduled_iters;
    streamk_mnk_next_index += scheduled_iters;

    if (k_block_id == 0) {
      slice_id = 0;
      slice_count = CEIL_DIV(kStreamKBlocks - scheduled_iters, streamk_mnk_total_iters) + 1;
    } else {
      slice_id = k_block_id / streamk_mnk_total_iters;
      uint32_t slice_first_block_iters = k_block_id - slice_id * streamk_mnk_total_iters;
      slice_count = CEIL_DIV(kStreamKBlocks - slice_first_block_iters, streamk_mnk_total_iters);
      if (slice_first_block_iters) {
        slice_id++;
        slice_count++;
      }
    }

    slice_id = slice_count - 1 - slice_id;

    locks_offset = streamk_mn_index - dp_mn_total_iters * gridDim.x / kCtaGroupSize;
    locks_offset = locks_offset * kCtaGroupSize + cluster_rank;

    return true;
  };

  CUDA_INLINE
  void fetch_moe_group_block() {
    if constexpr (kUseGroupedRaster || Ctx::kUseGatheredK) {
      const uint32_t *expert_m_block_offset = [&] {
        if constexpr (Ctx::kUseGatheredK) return ctx.smem.gk_m_block_offset;
        else return ctx.smem.expert_m_block_offset;
      }();
      expert_id = find_m_block_expert(expert_m_block_offset, m_block_id);
      const uint32_t first_block = expert_m_block_offset[expert_id];
      uint32_t expert_offset;
      if constexpr (kIsGroupedContiguousGemm) {
        expert_offset = ctx.smem.expert_offset[expert_id];
      } else {
        expert_offset = expert_id * expert_max_num_tokens;
      }
      m_offset = expert_offset + (m_block_id - first_block) * BlockShape::M;
      current_shape_m = expert_offset + ctx.smem.expert_tokens[expert_id];
      old_expert_id = expert_id;
      return;
    }
    uint32_t delta_m_block_id = m_block_id - old_m_block_id;
    m_block_in_expert += delta_m_block_id;

    while (m_block_in_expert >= current_expert_m_blocks) {
      uint32_t lane = threadIdx.x % 32;
      uint32_t index = expert_id + lane;
      uint32_t tokens = index < kNumExperts ? ctx.smem.expert_tokens[index] : 0;
      uint32_t blocks = CEIL_DIV(tokens, BlockShape::M);
      uint32_t prefix = blocks;
      PRAGMA_UNROLL
      for (uint32_t offset = 1; offset < 32; offset *= 2) {
        uint32_t preceding = __shfl_up_sync(0xffffffff, prefix, offset);
        if (lane >= offset) prefix += preceding;
      }
      uint32_t matches = __ballot_sync(0xffffffff, m_block_in_expert < prefix);
      if (matches) {
        uint32_t selected_lane = __ffs(matches) - 1;
        m_block_in_expert -= __shfl_sync(0xffffffff, prefix - blocks, selected_lane);
        current_expert_num_tokens = __shfl_sync(0xffffffff, tokens, selected_lane);
        current_expert_m_blocks = __shfl_sync(0xffffffff, blocks, selected_lane);
        expert_id += selected_lane;
        break;
      }
      m_block_in_expert -= __shfl_sync(0xffffffff, prefix, 31);
      expert_id += 32;
      current_expert_m_blocks = 0;
    }

    old_m_block_id = m_block_id;
    uint32_t offset_in_expert = m_block_in_expert * BlockShape::M;
    if constexpr (Ctx::kIsGroupedMaskedGemm) {
      m_offset = expert_id * expert_max_num_tokens + offset_in_expert;
      current_shape_m = expert_id * expert_max_num_tokens + current_expert_num_tokens;
    } else if constexpr (Ctx::kIsGroupedContiguousGemm) {
      m_offset = ctx.smem.expert_offset[expert_id] + offset_in_expert;
      current_shape_m = ctx.smem.expert_offset[expert_id] + current_expert_num_tokens;
    }

    old_expert_id = expert_id;
  };

  CUDA_INLINE
  void prefetch_moe_indices() {
    const uint32_t *ids = ctx.params.sorted_ids_ptr + m_block_id * BlockShape::M;
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < kRowsPerThread; i++) {
      uint32_t index = i * kNumLoadThreads + ctx.load_thread_id();
      if (index < BlockShape::M) row_ids[i] = ids[index];
    }
  }

  CUDA_INLINE
  void store_moe_indices() {
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < kRowsPerThread; i++) {
      uint32_t index = i * kNumLoadThreads + ctx.load_thread_id();
      if (index < BlockShape::M) {
        ctx.get_wr_row_index()[index] = row_ids[i];
        ctx.get_rd_row_index()[index] = row_ids[i] / ctx.params.top_k;
      }
    }
    ctx.sync_load_threads();
  }

  CUDA_INLINE
  void fetch_moe_index_block() {
    if (kUseWarpSpec && !ctx.is_load_thread()) return;
    prefetch_moe_indices();
    store_moe_indices();
  };
};
