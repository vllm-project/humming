#pragma once

#include <humming/kernel/common.cuh>

template <
    class MmaOpClass,
    class ProblemShape, class BlockShape, class WarpShape, class PadShape,
    class ElementA, class ElementQB, class ElementC, class ElementBS,
    class LayerConfig, class ComputeConfig, class TuningConfig>
__global__ __launch_bounds__(TuningConfig::kNumThreads, TuningConfig::kNumCtasPerSm) void humming(
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaA>::Type A,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaB>::Type B,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaC>::Type C,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaAS>::Type AS,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaAS2>::Type AS2,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBS>::Type BS,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBZP>::Type BZP,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBias>::Type Bias,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBS2>::Type BS2,
    const uint32_t *sorted_ids_ptr,
    const uint32_t *expert_ids_ptr,
    const uint32_t *num_tokens_padded_ptr,
    const uint32_t *expert_layout_ptr,
    CUtensorMap *tensor_map_buffer,
    int32_t *locks,
    uint32_t shape_m,
    uint32_t top_k,
    bool use_int64_expert_layout) {

  uint64_t debug_start_clock = debug_kernel_timer_start();
  constexpr uint32_t kNumStages = TuningConfig::kNumStages;
  constexpr bool kUsePdl = TuningConfig::kUsePdl;
  constexpr auto kSmemReuseMode = TuningConfig::kSmemReuseMode;
  constexpr bool kCanOverlapEpilogue = kSmemReuseMode == SmemReuseMode::NONE || (kSmemReuseMode == SmemReuseMode::LAST_STAGE && kNumStages >= 3);

  using SharedStorage = SharedStorage<
      MmaOpClass, BlockShape, WarpShape, ElementA, ElementQB, ElementBS,
      LayerConfig, ComputeConfig, TuningConfig>;
  using Ctx = KernelContext<
      MmaOpClass, ProblemShape, BlockShape, WarpShape, PadShape,
      ElementA, ElementQB, ElementC, ElementBS,
      LayerConfig, ComputeConfig, TuningConfig>;
  using Scheduler = Scheduler<Ctx>;
  using ProducerPipeline = ProducerPipeline<Ctx, kSmemReuseMode == SmemReuseMode::NONE>;
  using ConsumerPipeline = ConsumerPipeline<Ctx, ProducerPipeline::kUseContinuousRing>;
  using MainloopArithmetic = MainloopArithmetic<Ctx>;
  using EpilogueArithmetic = EpilogueArithmetic<Ctx>;
  using MMA = Mma<Ctx, MainloopArithmetic>;
  using Epilogue = EpiloguePipeline<Ctx, MMA, EpilogueArithmetic>;
  using S2RMemoryPipeline = S2RMemoryPipeline<Ctx, MMA, Epilogue>;

  extern __shared__ int4 shared_memory[];
  auto &smem = *reinterpret_cast<SharedStorage *>(shared_memory);

  const KernelParams params{
      shape_m, top_k, use_int64_expert_layout,
      param_to_ptr(A), param_to_ptr(B), param_to_ptr(AS), param_to_ptr(AS2), param_to_ptr(BS),
      param_to_ptr(BZP), param_to_ptr(Bias), param_to_ptr(C), param_to_ptr(BS2),
      sorted_ids_ptr, expert_ids_ptr, num_tokens_padded_ptr, expert_layout_ptr,
      tensor_map_buffer, locks};
  auto ctx = Ctx(smem, params);

  if (ctx.is_load_thread()) ProducerPipeline::init_mbarrier(ctx);

  mbarrier_init_sync<((TuningConfig::kMultiCastSizeA * TuningConfig::kMultiCastSizeB) > 1)>();

  // Wait before constructing Scheduler so both producer and consumer warp groups
  // observe routing metadata written by the preceding kernel.
  constexpr bool kWaitPdlBeforeScheduler = kUsePdl && (Ctx::kIsIndexedGemm || Ctx::kIsGroupedGemm);
  if constexpr (kWaitPdlBeforeScheduler) {
    griddepcontrol_wait();
  }
  auto scheduler = Scheduler(ctx);

  bool pdl_waited = false;

  if (ctx.is_load_thread()) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(TuningConfig::kProducerRegisters));

    auto producer = ProducerPipeline(ctx);
    if constexpr (Ctx::kIsIndexedGemm) producer.wait_math_epilogue();
    while (scheduler.template get_next_block<Ctx::kIsIndexedGemm>()) {
      debug_kernel_timeout_check(debug_start_clock);
      uint32_t &slice_iters = scheduler.slice_iters;

      if constexpr (Ctx::kIsIndexedGemm) {
        producer.seek_weight(scheduler.expert_id, scheduler.n_block_id, scheduler.k_block_id);
      } else {
        producer.seek(scheduler.expert_id, scheduler.m_block_id, scheduler.n_block_id, scheduler.k_block_id, scheduler.current_shape_m, scheduler.m_offset);
      }
      if constexpr (!Ctx::kIsIndexedGemm) {
        producer.prefetch_stage();
        producer.wait_math_epilogue();
      }
      if constexpr (Ctx::kIsIndexedGemm) {
        producer.wait_stage(0, ProducerPipeline::kUseContinuousRing);
        producer.template load_weight_stage<true, true>(0);
        scheduler.fetch_moe_index_block();
        producer.seek_activation(
            scheduler.expert_id, scheduler.m_block_id, scheduler.k_block_id,
            scheduler.current_shape_m, scheduler.m_offset);
      }
      if constexpr (kUsePdl) {
        if (!pdl_waited) {
          if constexpr (!kWaitPdlBeforeScheduler) griddepcontrol_wait();
          if (threadIdx.x == Ctx::kLoadThreadOffset) griddepcontrol_launch_dependents();
          pdl_waited = true;
        }
      }
      if constexpr (Ctx::kIsIndexedGemm) {
        producer.template load_activation_stage<true, true>(0);
        producer.template commit_stage<true>(0);
      } else {
        producer.wait_stage(0, ProducerPipeline::kUseContinuousRing);
        producer.template load_stage<true, true>(0);
      }
      unroll_for<1, MAX(kNumStages - 1, 2), TuningConfig::kProducerStageUnroll>([&](uint32_t stage_id) {
        producer.wait_stage(stage_id, ProducerPipeline::kUseContinuousRing && stage_id < slice_iters);
        producer.load_stage(stage_id, stage_id < slice_iters);
      });

      constexpr uint32_t kStaticSliceIters = Ctx::kNumKBlocks;
      const uint32_t num_slice_iters = Ctx::kUseStreamK ? slice_iters : kStaticSliceIters;
      auto produce_stage = [&](uint32_t stage_id, uint32_t slice_iter) {
        debug_kernel_timeout_check(debug_start_clock);
        const uint32_t remaining_iters = num_slice_iters - slice_iter;
        if (remaining_iters == 1) producer.load_channel();
        const bool has_next_stage = kNumStages == 2 ? remaining_iters > kNumStages : remaining_iters >= kNumStages;
        producer.wait_stage(stage_id, !ProducerPipeline::kUseContinuousRing || has_next_stage);
        if constexpr (kNumStages == 2) {
          producer.load_stage(stage_id, has_next_stage);
        } else {
          producer.load_stage(stage_id + kNumStages - 1, has_next_stage);
        }
      };

      const uint32_t num_full_stage_cycles = num_slice_iters / kNumStages;
      for (uint32_t cycle_id = 0; cycle_id < num_full_stage_cycles; cycle_id++) {
        unroll_for<0, kNumStages, TuningConfig::kProducerStageUnroll>([&](uint32_t stage_id) {
          produce_stage(stage_id, cycle_id * kNumStages + stage_id);
        });
      }
      const uint32_t tail_stage_iters = num_slice_iters % kNumStages;
      unroll_for<0, kNumStages, TuningConfig::kProducerStageUnroll>([&](uint32_t stage_id) {
        if (stage_id < tail_stage_iters) {
          produce_stage(stage_id, num_full_stage_cycles * kNumStages + stage_id);
        }
      });
      if constexpr (Ctx::kIsIndexedGemm) {
        ctx.row_index_buffer ^= 1;
        producer.wait_math_epilogue();
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(TuningConfig::kConsumerRegisters));

    auto mainloop_arith = MainloopArithmetic();
    auto epilogue_arith = EpilogueArithmetic();
    auto mma = MMA(ctx, mainloop_arith);
    auto epilogue = Epilogue(ctx, epilogue_arith);
    auto consumer = ConsumerPipeline(ctx);
    auto s2r_pipe = S2RMemoryPipeline(ctx, mma, epilogue);

    consumer.arrive(kNumStages);

    while (scheduler.get_next_block()) {
      debug_kernel_timeout_check(debug_start_clock);
      mma.zero_accum();

      uint32_t &slice_iters = scheduler.slice_iters;
      epilogue.seek(scheduler.expert_id, scheduler.m_block_id, scheduler.n_block_id, scheduler.current_shape_m, scheduler.m_offset);
      epilogue.set_streamk_state(scheduler.slice_count, scheduler.slice_id, scheduler.locks_offset);
      s2r_pipe.seek(scheduler.m_offset);

      consumer.wait_stage<true>(kNumStages);
      s2r_pipe.load_stage_iter<true>(consumer.get_stage_id(0), 0);
      mma.transform_b(0, 0);

      constexpr uint32_t kStaticSliceIters = Ctx::kNumKBlocks;
      const uint32_t num_slice_iters = Ctx::kUseStreamK ? slice_iters : kStaticSliceIters;
      constexpr uint32_t kNextStageNever = 0;
      constexpr uint32_t kNextStageAlways = 1;
      constexpr uint32_t kNextStageRuntime = 2;

      auto consume_stage = [&](uint32_t logical_stage_id, uint32_t slice_iter, auto next_stage_mode) {
        constexpr uint32_t kNextMode = decltype(next_stage_mode)::value;
        const bool has_next_stage =
            kNextMode == kNextStageAlways ? true : (kNextMode == kNextStageNever ? false : (slice_iter + 1 < num_slice_iters));
        const uint32_t stage_id = consumer.get_stage_id(logical_stage_id);
        const uint32_t next_stage = ConsumerPipeline::next_stage_id(stage_id);
        debug_kernel_timeout_check(debug_start_clock);
        PRAGMA_UNROLL
        for (uint32_t warp_iter_id = 0; warp_iter_id < Ctx::kWarpIters; warp_iter_id++) {
          const uint32_t target_stage = (warp_iter_id == Ctx::kWarpIters - 1) ? next_stage : stage_id;
          const uint32_t next_warp_iter = (warp_iter_id + 1 == Ctx::kWarpIters) ? 0 : (warp_iter_id + 1);
          // Keep register operands live until wait_and_promote while prefetching
          // the next stage/fragment and delaying scale loads until promotion.
          if constexpr (Ctx::kWgmmaSplitIssueWait)
            mma.issue(stage_id, warp_iter_id);
          else if constexpr (Ctx::kWarpIters == 1)
            mma.run(stage_id, warp_iter_id);
          if (warp_iter_id == Ctx::kWarpIters - 1 && has_next_stage) {
            consumer.template wait_stage<false, false>(next_stage);
          }
          if constexpr (!Ctx::kUseWgmma) {
            if (warp_iter_id == Ctx::kWarpIters - 1) {
              if constexpr (Ctx::kWarpIters > 1 && ProducerPipeline::kHasStageTmaMBarrier)
                asm volatile("fence.acq_rel.cta;" ::: "memory");
              consumer.arrive_stage(stage_id, next_stage);
            }
          }
          const bool use_late_scale_prefetch = Ctx::kUseWgmmaLateScalePrefetch && warp_iter_id == Ctx::kWarpIters - 1;
          const bool has_next_fragment = warp_iter_id + 1 < Ctx::kWarpIters || has_next_stage;
          if (has_next_fragment) {
            if (use_late_scale_prefetch)
              s2r_pipe.load_stage_iter_data_direct(target_stage, next_warp_iter);
            else
              s2r_pipe.load_stage_iter_direct(target_stage, next_warp_iter);
          }
          if constexpr (Ctx::kWgmmaSplitIssueWait)
            mma.wait_and_promote(stage_id, warp_iter_id);
          else if constexpr (Ctx::kWarpIters > 1)
            mma.run(stage_id, warp_iter_id);
          if (has_next_fragment) {
            if (use_late_scale_prefetch)
              s2r_pipe.load_stage_iter_scales_direct(target_stage, next_warp_iter);
            mma.transform_b(next_warp_iter % 2, next_warp_iter);
          }
          if constexpr (Ctx::kUseWgmma) {
            if (warp_iter_id == Ctx::kWarpIters - 1) consumer.arrive_stage(stage_id, next_stage);
          }
        }
      };

      constexpr uint32_t kStageCycleIters = ProducerPipeline::kUseContinuousRing ? MIN(kNumStages, kStaticSliceIters) : kNumStages;
      if constexpr (TuningConfig::kConsumerStageUnroll < kStageCycleIters) {
        constexpr uint32_t kStageUnroll = TuningConfig::kConsumerStageUnroll;
        const uint32_t num_main_iters = num_slice_iters - 1;
        const uint32_t main_chunks = num_main_iters / kStageUnroll;
        const uint32_t main_rem = num_main_iters % kStageUnroll;
        uint32_t logical_stage_id = 0;

        for (uint32_t chunk = 0; chunk < main_chunks; ++chunk) {
          static_for<0, kStageUnroll>([&](auto idx) {
            (void)idx;
            consume_stage(logical_stage_id, 0, CompileTimeConstant<kNextStageAlways>{});
            if constexpr (!ProducerPipeline::kUseContinuousRing) {
              logical_stage_id = ConsumerPipeline::next_stage_id(logical_stage_id);
            }
          });
        }
        if constexpr (kStageUnroll == 2) {
          if (main_rem != 0) {
            consume_stage(logical_stage_id, 0, CompileTimeConstant<kNextStageAlways>{});
            if constexpr (!ProducerPipeline::kUseContinuousRing) {
              logical_stage_id = ConsumerPipeline::next_stage_id(logical_stage_id);
            }
          }
        } else if constexpr (kStageUnroll > 2) {
          PRAGMA_UNROLL_COUNT(1)
          for (uint32_t rem = 0; rem < main_rem; ++rem) {
            consume_stage(logical_stage_id, 0, CompileTimeConstant<kNextStageAlways>{});
            if constexpr (!ProducerPipeline::kUseContinuousRing) {
              logical_stage_id = ConsumerPipeline::next_stage_id(logical_stage_id);
            }
          }
        }
        consume_stage(logical_stage_id, 0, CompileTimeConstant<kNextStageNever>{});
      } else if constexpr (Ctx::kUseStreamK) {
        const uint32_t num_main_iters = num_slice_iters - 1;
        const uint32_t main_full_cycles = num_main_iters / kStageCycleIters;
        const uint32_t main_rem = num_main_iters % kStageCycleIters;

        for (uint32_t cycle_id = 0; cycle_id < main_full_cycles; ++cycle_id) {
          static_for<0, kStageCycleIters>([&](auto idx) {
            constexpr uint32_t st = decltype(idx)::value;
            consume_stage(st, 0, CompileTimeConstant<kNextStageAlways>{});
          });
        }
        uint32_t logical_stage_id = 0;
        if constexpr (kStageCycleIters > 1) {
          PRAGMA_UNROLL_COUNT(1)
          for (uint32_t rem = 0; rem < main_rem; ++rem) {
            consume_stage(logical_stage_id, 0, CompileTimeConstant<kNextStageAlways>{});
            if constexpr (!ProducerPipeline::kUseContinuousRing) {
              logical_stage_id = ConsumerPipeline::next_stage_id(logical_stage_id);
            }
          }
        }
        consume_stage(logical_stage_id, 0, CompileTimeConstant<kNextStageNever>{});
      } else {
        constexpr uint32_t kFullStageCycles = kStaticSliceIters / kStageCycleIters;
        constexpr uint32_t kTailStageIters = kStaticSliceIters % kStageCycleIters;
        if constexpr (kFullStageCycles > 0) {
          for (uint32_t cycle_id = 0; cycle_id < kFullStageCycles; ++cycle_id) {
            static_for<0, kStageCycleIters>([&](auto idx) {
              constexpr uint32_t st = decltype(idx)::value;
              constexpr uint32_t kNextMode =
                  (kTailStageIters > 0 || st + 1 < kStageCycleIters)
                      ? kNextStageAlways
                      : (kFullStageCycles == 1 ? kNextStageNever : kNextStageRuntime);
              consume_stage(st, cycle_id * kStageCycleIters + st, CompileTimeConstant<kNextMode>{});
            });
          }
        }
        if constexpr (kTailStageIters > 0) {
          static_for<0, kTailStageIters>([&](auto idx) {
            constexpr uint32_t st = decltype(idx)::value;
            constexpr uint32_t kNextMode =
                (st + 1 < kTailStageIters) ? kNextStageAlways : kNextStageNever;
            consume_stage(st, 0, CompileTimeConstant<kNextMode>{});
          });
        }
      }


      consumer.wait_channel();
      s2r_pipe.load_channel(scheduler.slice_id);

      if constexpr (kCanOverlapEpilogue) consumer.arrive(kNumStages);
      epilogue.call(mma.final_regs_c_as_ptr());
      // Separate output storage is drained at the next epilogue entry, before reuse.
      if constexpr (TuningConfig::kUseTmaC && kSmemReuseMode != SmemReuseMode::NONE) tma_wait_store_group<0, true>();
      if constexpr (!kCanOverlapEpilogue) consumer.arrive(kNumStages);
      if constexpr (Ctx::kIsIndexedGemm) ctx.row_index_buffer ^= 1;
    }
  }

  // The final tile has no following epilogue entry to drain its TMA reads.
  if constexpr (TuningConfig::kUseTmaC && kSmemReuseMode == SmemReuseMode::NONE) {
    if (ctx.is_math_thread()) tma_wait_store_group<0, true>();
  }
  __syncthreads();
  if constexpr (TuningConfig::kMultiCastSizeA * TuningConfig::kMultiCastSizeB > 1) {
    asm volatile("barrier.cluster.arrive;\n");
    asm volatile("barrier.cluster.wait;\n");
  }
};
