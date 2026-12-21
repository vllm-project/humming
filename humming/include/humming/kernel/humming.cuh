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
  constexpr uint32_t kNumThreads = TuningConfig::kNumThreads;
  constexpr uint32_t kNumStages = TuningConfig::kNumStages;
  constexpr bool kUsePdl = TuningConfig::kUsePdl;

  using SharedStorage = SharedStorage<
      MmaOpClass, BlockShape, WarpShape, ElementA, ElementQB, ElementBS,
      LayerConfig, ComputeConfig, TuningConfig>;
  using Ctx = KernelContext<
      MmaOpClass, ProblemShape, BlockShape, WarpShape, PadShape,
      ElementA, ElementQB, ElementC, ElementBS,
      LayerConfig, ComputeConfig, TuningConfig>;
  using Scheduler = Scheduler<Ctx>;
  using ProducerPipeline = ProducerPipeline<Ctx>;
  using ConsumerPipeline = ConsumerPipeline<Ctx>;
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

  auto mainloop_arith = MainloopArithmetic();
  auto epilogue_arith = EpilogueArithmetic();
  auto mma = MMA(ctx, mainloop_arith);
  auto epilogue = Epilogue(ctx, epilogue_arith);
  auto producer = ProducerPipeline(ctx);
  auto consumer = ConsumerPipeline(ctx);
  auto s2r_pipe = S2RMemoryPipeline(ctx, mma, epilogue);

  producer.init_mbarrier();
  mbarrier_init_sync<((TuningConfig::kMultiCastSizeA * TuningConfig::kMultiCastSizeB) > 1)>();

  // Indexed/grouped MoE schedulers read device-side routing metadata produced
  // by the preceding kernel, so wait on PDL before constructing Scheduler.
  constexpr bool kWaitPdlBeforeScheduler = kUsePdl && (Ctx::kIsIndexedGemm || Ctx::kIsGroupedGemm);
  if constexpr (kWaitPdlBeforeScheduler) {
    griddepcontrol_wait();
  }
  auto scheduler = Scheduler(ctx);

  bool pdl_waited = false;
  while (scheduler.template get_next_block<Ctx::kIsIndexedGemm>()) {
    debug_kernel_timeout_check(debug_start_clock);
    mma.zero_accum();
    __syncthreads();

    uint32_t &slice_iters = scheduler.slice_iters;
    constexpr bool kSkipPaddedK = [] {
      if constexpr (Ctx::kUseWgmma || Ctx::kUseWmma) return MMA::should_skip_padded_k();
      else return false;
    }();
    constexpr uint32_t kValidK = ProblemShape::K - PadShape::K;
    constexpr uint32_t kStaticSliceIters = Ctx::kNumKBlocks;
    constexpr bool kHasPartialKBlock = kSkipPaddedK && kValidK % BlockShape::K != 0;
    const uint32_t num_slice_iters = Ctx::kUseStreamK ? slice_iters : kStaticSliceIters;
    const uint32_t num_loop_iters = num_slice_iters - (kHasPartialKBlock ? 1 : 0);
    if constexpr (Ctx::kIsIndexedGemm) {
      scheduler.prefetch_moe_indices();
      producer.seek_weight(scheduler.expert_id, scheduler.n_block_id, scheduler.k_block_id);
    } else {
      producer.seek(scheduler.expert_id, scheduler.m_block_id, scheduler.n_block_id, scheduler.k_block_id, scheduler.current_shape_m, scheduler.m_offset);
    }
    s2r_pipe.seek(scheduler.m_offset);
    if constexpr (Ctx::kUseTmaA) producer.prefetch_stage();
    epilogue.seek(scheduler.expert_id, scheduler.m_block_id, scheduler.n_block_id, scheduler.current_shape_m, scheduler.m_offset);
    epilogue.set_streamk_state(scheduler.slice_count, scheduler.slice_id, scheduler.locks_offset);

    if constexpr (TuningConfig::kUseTmaC) {
      tma_wait_store_group<0, true>();
      __syncthreads();
    }
    if constexpr (Ctx::kIsIndexedGemm) {
      producer.template load_weight_stage<true, true>(0);
      scheduler.store_moe_indices();
      producer.seek_activation(
          scheduler.expert_id, scheduler.m_block_id, scheduler.k_block_id,
          scheduler.current_shape_m, scheduler.m_offset);
    }
    if constexpr (kUsePdl) {
      if (!pdl_waited) {
        if constexpr (!kWaitPdlBeforeScheduler) griddepcontrol_wait();
        if (threadIdx.x == 0) griddepcontrol_launch_dependents();
        pdl_waited = true;
      }
    }
    if constexpr (Ctx::kIsIndexedGemm) {
      producer.template load_activation_stage<true, true>(0);
      producer.template commit_stage<true>(0);
    } else {
      producer.template load_stage<true, true>(0);
    }
    unroll_for<1, MAX(kNumStages - 1, 2), TuningConfig::kProducerStageUnroll>([&](uint32_t stage_id) {
      producer.load_stage(stage_id, stage_id < num_slice_iters);
    });

    consumer.template wait_stage<true>(kNumStages);
    s2r_pipe.template load_stage_iter<true>(0, 0);
    mma.transform_b(0, 0);

    constexpr uint32_t kDrainIters = MAX(kNumStages - 1, 2);
    auto consume_stage = [&](uint32_t stage_id, uint32_t slice_iter, auto is_partial_k_block, auto is_steady) {
      constexpr bool kInPartialKBlock = decltype(is_partial_k_block)::value != 0;
      constexpr bool kIsSteady = decltype(is_steady)::value != 0;
      auto run_mma = [&](uint32_t warp_iter_id) {
        if constexpr (Ctx::kUseWgmma || Ctx::kUseWmma) mma.template run<kInPartialKBlock>(stage_id, warp_iter_id);
        else mma.run(stage_id, warp_iter_id);
      };
      debug_kernel_timeout_check(debug_start_clock);
      const uint32_t next_stage = ConsumerPipeline::next_stage_id(stage_id);
      const uint32_t prev_stage = ConsumerPipeline::prev_stage_id(stage_id);
      const uint32_t remaining_iters = kIsSteady ? (kDrainIters + 1) : (num_slice_iters - slice_iter);
      if constexpr (!kIsSteady) {
        if (remaining_iters == 1) producer.load_channel();
      }
      PRAGMA_UNROLL
      for (uint32_t warp_iter_id = 0; warp_iter_id < Ctx::kWarpIters; warp_iter_id++) {
        const uint32_t target_stage = (warp_iter_id == Ctx::kWarpIters - 1) ? next_stage : stage_id;
        const uint32_t next_warp_iter = (warp_iter_id + 1 == Ctx::kWarpIters) ? 0 : (warp_iter_id + 1);
        if constexpr (Ctx::kWgmmaSplitIssueWait) {
          mma.template issue<kInPartialKBlock>(stage_id, warp_iter_id);
          if constexpr (Ctx::kWarpIters == 1) {
            // Refill a different stage; the current WGMMA stage stays live until wait.
            __syncthreads();
            if constexpr (kNumStages > 2)
              producer.template load_stage<true, false, false>(prev_stage, kIsSteady || remaining_iters >= kNumStages);
          }
          if (warp_iter_id == Ctx::kWarpIters - 1 && (kIsSteady || remaining_iters > 1))
            consumer.template wait_stage<false, false>(next_stage);
          const bool use_late_scale_prefetch = Ctx::kUseWgmmaLateScalePrefetch && warp_iter_id == Ctx::kWarpIters - 1;
          if (use_late_scale_prefetch)
            s2r_pipe.load_stage_iter_data_direct(target_stage, next_warp_iter);
          else
            s2r_pipe.load_stage_iter_direct(target_stage, next_warp_iter);
          mma.wait_and_promote(stage_id, warp_iter_id);
          if (use_late_scale_prefetch)
            s2r_pipe.load_stage_iter_scales_direct(target_stage, next_warp_iter);

          if (Ctx::kWarpIters > 1 && warp_iter_id == Ctx::kWarpIters - 2) {
            __syncthreads();
            if constexpr (kNumStages > 2)
              producer.template load_stage<true, false, false>(prev_stage, kIsSteady || remaining_iters >= kNumStages);
          }
        } else {
          if constexpr (Ctx::kWarpIters == 1) {
            run_mma(warp_iter_id);
            __syncthreads();
            if constexpr (kNumStages > 2) {
              producer.template load_stage<true, false, false>(prev_stage, kIsSteady || remaining_iters >= kNumStages);
            }
          }
          if (warp_iter_id == Ctx::kWarpIters - 1 && (kIsSteady || remaining_iters > 1)) {
            consumer.template wait_stage<false, false>(next_stage);
          }
          constexpr bool kDeferScalePrefetch = Ctx::kUseWgmma && ElementA::kBits < 16 &&
                                               (Ctx::kPreserveASForPromotion || Ctx::kPreserveBSForPromotion);
          if constexpr (kDeferScalePrefetch) {
            s2r_pipe.load_stage_iter_data_direct(target_stage, next_warp_iter);
            if constexpr (Ctx::kWarpIters > 1) run_mma(warp_iter_id);
            s2r_pipe.load_stage_iter_scales_direct(target_stage, next_warp_iter);
          } else {
            s2r_pipe.load_stage_iter_direct(target_stage, next_warp_iter);
            if constexpr (Ctx::kWarpIters > 1) run_mma(warp_iter_id);
          }
          if (Ctx::kWarpIters > 1 && warp_iter_id == Ctx::kWarpIters - 2) {
            __syncthreads();
            if constexpr (kNumStages > 2) {
              producer.template load_stage<true, false, false>(prev_stage, kIsSteady || remaining_iters >= kNumStages);
            }
          }
        }
        mma.transform_b(next_warp_iter % 2, next_warp_iter);
      }
      if constexpr (kNumStages == 2) {
        producer.template load_stage<true, false, false>(stage_id, kIsSteady || remaining_iters > kNumStages);
      }
    };

    if constexpr (TuningConfig::kConsumerStageUnroll < kNumStages) {
      constexpr uint32_t kStageUnroll = TuningConfig::kConsumerStageUnroll;
      const uint32_t steady_iters = num_loop_iters > kDrainIters ? (num_loop_iters - kDrainIters) : 0;
      const uint32_t steady_chunks = steady_iters / kStageUnroll;
      const uint32_t steady_iters_aligned = steady_chunks * kStageUnroll;
      uint32_t stage_id = 0;

      for (uint32_t chunk = 0; chunk < steady_chunks; ++chunk) {
        static_for<0, kStageUnroll>([&](auto idx) {
          (void)idx;
          consume_stage(stage_id, 0, CompileTimeConstant<0>{}, CompileTimeConstant<1>{});
          stage_id = ConsumerPipeline::next_stage_id(stage_id);
        });
      }

      PRAGMA_UNROLL_COUNT(1)
      for (uint32_t iter = steady_iters_aligned; iter < num_loop_iters; ++iter) {
        consume_stage(stage_id, iter, CompileTimeConstant<0>{}, CompileTimeConstant<0>{});
        stage_id = ConsumerPipeline::next_stage_id(stage_id);
      }
    } else {
      const uint32_t num_full_stage_cycles = num_loop_iters / kNumStages;
      for (uint32_t cycle_id = 0; cycle_id < num_full_stage_cycles; cycle_id++) {
        static_for<0, kNumStages>([&](auto idx) {
          constexpr uint32_t st = decltype(idx)::value;
          consume_stage(st, cycle_id * kNumStages + st, CompileTimeConstant<0>{}, CompileTimeConstant<0>{});
        });
      }
      const uint32_t tail_stage_iters = num_loop_iters % kNumStages;
      static_for<0, kNumStages>([&](auto idx) {
        constexpr uint32_t st = decltype(idx)::value;
        if (st < tail_stage_iters) {
          consume_stage(st, num_full_stage_cycles * kNumStages + st, CompileTimeConstant<0>{}, CompileTimeConstant<0>{});
        }
      });
    }
    if constexpr (kHasPartialKBlock) {
      consume_stage((kStaticSliceIters - 1) % kNumStages, kStaticSliceIters - 1, CompileTimeConstant<1>{}, CompileTimeConstant<0>{});
    }

    consumer.wait_channel();
    s2r_pipe.load_channel(scheduler.slice_id);
    __syncthreads();
    epilogue.call(mma.final_regs_c_as_ptr());
  }

  __syncthreads();
  if constexpr (TuningConfig::kMultiCastSizeA * TuningConfig::kMultiCastSizeB > 1) {
    asm volatile("barrier.cluster.arrive;\n");
    asm volatile("barrier.cluster.wait;\n");
  }
};
