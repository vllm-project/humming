import math
from collections.abc import Callable, Iterable, Iterator

from humming import dtypes
from humming.config import ComputeConfig, GemmType, MmaType, TuningConfig
from humming.config.mma import get_register_budget_error, get_warp_spec_registers
from humming.tune.candidate import DeviceProfile, TuningProblem
from humming.tune.strategies.base import Strategy
from humming.utils.math import round_up
from humming.utils.smem import estimate_smem_size_config

_MAX_SK_SLICES_PER_TILE = 10


class BaseMmaStrategy(Strategy):
    """Shared scheduling, geometry, L2 raster/evict, and resource helpers for Dense MMA strategies."""

    backend = MmaType.MMA
    architectures: tuple[int, ...] = ()
    max_candidates: int = 16
    evict_l2_ratio: float = 0.0
    guard_dp_sm_saturated: bool = False

    @classmethod
    def _matches_device(cls, device: DeviceProfile) -> bool:
        return device.sm_version in cls.architectures

    @staticmethod
    def _k_scale(problem: TuningProblem) -> int:
        return 16 // problem.layer_config.a_dtype.num_bits

    @classmethod
    def _effective_k(cls, problem: TuningProblem) -> int:
        layer = problem.layer_config
        return (layer.shape_k - layer.pad_shape_k) // cls._k_scale(problem)

    def _is_dense_device_match(self, problem: TuningProblem, *, batch_invariant: bool = False) -> bool:
        layer, device = problem.layer_config, problem.device
        has_device = (
            device.sm_version == layer.sm_version
            and self._matches_device(device)
            and not device.is_ppu
            and bool(device.num_sms)
        )
        has_dense = problem.gemm_type == GemmType.DENSE and not layer.num_experts
        return has_device and has_dense and problem.use_batch_invariant == batch_invariant

    def _default_evict_weights(self, problem: TuningProblem, rows: int) -> bool:
        if rows < problem.shape_m:
            return False
        l2_bytes = problem.device.l2_cache_size or 0
        if not l2_bytes or self.evict_l2_ratio <= 0.0:
            return True
        layer = problem.layer_config
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        weight_bytes = shape_n * shape_k * (layer.b_dtype.num_bits / 8.0)
        return weight_bytes > self.evict_l2_ratio * l2_bytes

    def _fits_tuning_resources(self, problem: TuningProblem, config: dict) -> bool:
        layer, device = problem.layer_config, problem.device
        fields = {key: value for key, value in config.items() if key != "num_sms"}
        try:
            tuning = TuningConfig(**fields)
        except Exception:
            return False
        exceeds_threads = (
            tuning.num_threads > 1024
            or tuning.num_threads * tuning.num_ctas_per_sm > device.max_threads_per_sm
        )
        if exceeds_threads:
            return False
        if tuning.use_warp_spec and (tuning.num_math_threads % 128 != 0 or not tuning.use_tma):
            return False

        reg_err = get_register_budget_error(
            layer,
            tuning,
            use_f16_accum=problem.use_f16_accum,
            registers_per_sm=device.max_registers_per_sm,
        )
        if reg_err is not None:
            return False

        compute = ComputeConfig(
            gemm_type=problem.gemm_type,
            use_f16_accum=problem.use_f16_accum,
            use_batch_invariant=problem.use_batch_invariant,
            use_m_major_input_scale=problem.use_m_major_input_scale,
        )
        shared = estimate_smem_size_config(layer, compute, tuning)
        if shared > device.max_smem_size:
            return False
        if tuning.num_ctas_per_sm == 1:
            return shared <= device.resident_smem_size
        resident = (shared + device.reserved_smem_per_block) * tuning.num_ctas_per_sm
        return resident <= device.resident_smem_size

    @staticmethod
    def _is_depth_aligned_to_scales(problem: TuningProblem, depth: int) -> bool:
        layer = problem.layer_config
        for group_size in (layer.weight_scale_group_size, layer.input_scale_group_size):
            if group_size > 0 and group_size % depth != 0 and depth % group_size != 0:
                return False
        return True

    @staticmethod
    def _math_register_budget(problem: TuningProblem, config: dict) -> int:
        """Return available registers per math thread on the target device."""
        device = problem.device
        fields = {key: value for key, value in config.items() if key != "num_sms"}
        tuning = TuningConfig(**fields)
        if tuning.use_warp_spec:
            try:
                _, math_budget = get_warp_spec_registers(
                    problem.layer_config, tuning, device.max_registers_per_sm
                )
                return math_budget
            except ValueError:
                return 0
        total_threads = tuning.num_threads * tuning.num_ctas_per_sm
        if total_threads <= 0:
            return 0
        return min(255, (device.max_registers_per_sm // total_threads) // 8 * 8)

    @classmethod
    def _mma_spill_excess(cls, problem: TuningProblem, config: dict, *, has_partial: bool) -> int:
        """Estimate per-thread register demand above the SM budget to avoid local-memory spills."""
        layer = problem.layer_config
        wm, wn, _ = config["warp_shape"]
        accum_div = 64 if problem.use_f16_accum else 32
        accum_regs = (wm * wn) // accum_div
        if has_partial:
            accum_regs = (accum_regs * 3) // 2
        mma_type = config.get("mma_type", "mma")
        is_native = mma_type == "mxmma" or layer.a_dtype.num_bits == layer.b_dtype.num_bits
        is_int4_a = layer.a_dtype.is_integer_type and layer.a_dtype.num_bits == 4
        is_emulated_i4 = problem.device.sm_version >= 90 and is_int4_a
        # wmma.cuh inner-loops over M (double-buffered A: wm/2) while streaming N (single-buffered B: wn/4).
        operand_regs = wm // 2 + wn // 4
        if mma_type == "wgmma":
            non_accum = (36 if is_native else 68) + (16 if has_partial else 0)
        elif layer.use_block_scaled_mma:
            non_accum = operand_regs + 64
        else:
            non_accum = (
                operand_regs
                + (32 if is_native else 40)
                + (48 if is_emulated_i4 else 0)
                + (16 if has_partial else 0)
            )
        avail = cls._math_register_budget(problem, config)
        return max(0, accum_regs + non_accum - avail)

    @staticmethod
    def _tile_geometry(problem: TuningProblem, config: dict) -> tuple[int, int, int, int]:
        assert problem.device.num_sms is not None
        rows, cols, _ = config["block_shape"]
        cta_group = config.get("umma_cta_group_size", 1)
        mc_a = config.get("multi_cast_size_a", 1) * cta_group
        mc_b = config.get("multi_cast_size_b", 1)
        cluster_size = mc_a * mc_b
        shape_n = problem.layer_config.shape_n - problem.layer_config.pad_shape_n
        m_groups = math.ceil(problem.shape_m / (rows * mc_b))
        n_groups = math.ceil(shape_n / (cols * mc_a))
        tiles = m_groups * n_groups * cluster_size
        grid = ((problem.device.num_sms * config["num_ctas_per_sm"]) // cluster_size) * cluster_size
        waves = math.ceil(tiles / max(1, grid))
        padding = round_up(problem.shape_m, rows * mc_b) * round_up(shape_n, cols * mc_a)
        return tiles, grid, waves, padding

    def _get_raster_group(
        self,
        problem: TuningProblem,
        rows: int,
        cols: int,
        *,
        use_stream_k: bool = False,
        multi_cast_a: int = 1,
        multi_cast_b: int = 1,
    ) -> int:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        l2_bytes = device.l2_cache_size or 0
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        m_groups = math.ceil(problem.shape_m / (rows * multi_cast_b))
        n_groups = math.ceil(shape_n / (cols * multi_cast_a))
        if not l2_bytes or m_groups <= 1 or n_groups <= 1:
            return 1

        cluster_size = multi_cast_a * multi_cast_b
        if use_stream_k and m_groups == 2 and m_groups * n_groups * cluster_size <= device.num_sms:
            return 1

        bytes_a = layer.a_dtype.num_bits / 8.0
        bytes_b = layer.b_dtype.num_bits / 8.0
        if shape_n * shape_k * bytes_b <= 0.50 * l2_bytes:
            return 1

        reserve = min(0.5, 0.12 + 0.28 * bytes_b / bytes_a)
        act_budget = (1.0 - reserve) * l2_bytes
        upper_bound = int(act_budget / (rows * multi_cast_b * shape_k * bytes_a))
        # scheduler.cuh clamps kRasterGroupM to m_blocks at runtime, so keep the
        # compile-time template parameter independent of shape_m to avoid
        # compiling a distinct CUBIN for every intermediate M tile count.
        return max(1, min(upper_bound, 4096))

    def _can_flip_stream_k_in_refine(self, problem: TuningProblem, config: dict) -> bool:
        if self._disallows_stream_k(problem, config):
            return False
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        _, _, block_k = config["block_shape"]
        shape_k = layer.shape_k - layer.pad_shape_k
        k_iters = math.ceil(shape_k / block_k)
        bpg = self._stream_k_block_alignment(problem, block_k)
        if k_iters < max(4, 2 * bpg):
            return False
        cta_group = config.get("umma_cta_group_size", 1)
        mc_a = config.get("multi_cast_size_a", 1) * cta_group
        mc_b = config.get("multi_cast_size_b", 1)
        cluster_size = mc_a * mc_b
        cta_groups = (device.num_sms * config["num_ctas_per_sm"]) // cluster_size
        tiles, _, waves, _ = self._tile_geometry(problem, config)
        tile_groups = tiles // cluster_size
        if cta_groups <= 0 or tile_groups % cta_groups == 0:
            return False
        if config["use_stream_k"]:
            return True
        effective_k = self._effective_k(problem)
        is_int4 = layer.a_dtype == dtypes.int4
        min_sk_k = 512 if is_int4 else 1024
        max_sk_waves = 8 if ((is_int4 and k_iters >= 16) or effective_k >= 2048) else 5
        return effective_k >= min_sk_k and waves < max_sk_waves

    def _iter_refine_rasters(
        self,
        problem: TuningProblem,
        config: dict,
        *,
        m_groups: int,
        n_groups: int,
        multi_cast_a: int = 1,
        multi_cast_b: int = 1,
    ) -> tuple[int, ...]:
        layer, device = problem.layer_config, problem.device
        if m_groups <= 1 or n_groups <= 1:
            return ()
        cur_raster = config.get("raster_group_m", 1)
        l2_bytes = device.l2_cache_size or 0
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        weight_bytes = shape_n * shape_k * (layer.b_dtype.num_bits / 8.0)
        if l2_bytes and weight_bytes <= 0.20 * l2_bytes and cur_raster <= 1:
            return ()

        block_m, block_n, _ = config["block_shape"]
        formula = self._get_raster_group(
            problem,
            block_m,
            block_n,
            use_stream_k=config["use_stream_k"],
            multi_cast_a=multi_cast_a,
            multi_cast_b=multi_cast_b,
        )
        if formula > 1:
            raw: list[int] = [1, 4, 8, max(2, formula // 2), formula, min(4096, formula * 2)]
            if formula // 2 >= m_groups and m_groups > 2:
                # Try one shared power-of-2 split below m_groups without creating
                # M-specific compile-time raster values.
                mid_pow2 = 1 << ((m_groups - 1).bit_length() - 1)
                raw.insert(1, max(2, mid_pow2))
        else:
            raw = [1, 2, 4, 8]

        # scheduler.cuh clamps kRasterGroupM to m_blocks at runtime, so values
        # sharing min(raster, m_groups) execute identically at this M.
        seen_effective = {min(cur_raster, m_groups)}
        selected: list[int] = []
        for raster in dict.fromkeys(raw):
            if raster < 1 or raster == cur_raster:
                continue
            effective = min(raster, m_groups)
            if effective in seen_effective:
                continue
            seen_effective.add(effective)
            selected.append(raster)
        return tuple(selected)

    def _apply_schedule(self, problem: TuningProblem, config: dict, use_stream_k: bool) -> dict:
        assert problem.device.num_sms is not None
        cta_group = config.get("umma_cta_group_size", 1)
        mc_a = config.get("multi_cast_size_a", 1) * cta_group
        mc_b = config.get("multi_cast_size_b", 1)
        cluster_size = mc_a * mc_b
        ctas = config["num_ctas_per_sm"]
        tiles, _, _, _ = self._tile_geometry(problem, config)
        max_sms = (problem.device.num_sms // cluster_size) * cluster_size

        if use_stream_k:
            sms = max_sms
        else:
            needed_sms = math.ceil(tiles / ctas)
            if cluster_size > 1:
                min_sms_unit = cluster_size // math.gcd(cluster_size, ctas)
                needed_sms = round_up(max(min_sms_unit, needed_sms), min_sms_unit)
            sms = min(max_sms, needed_sms)

        updates: dict = {"use_stream_k": use_stream_k, "num_sms": sms}
        if config.get("raster_group_m") is None:
            rows, cols, _ = config["block_shape"]
            updates["raster_group_m"] = self._get_raster_group(
                problem,
                rows,
                cols,
                use_stream_k=use_stream_k,
                multi_cast_a=mc_a,
                multi_cast_b=mc_b,
            )
        return config | updates

    def _disallows_stream_k(self, problem: TuningProblem, config: dict) -> bool:
        return False

    @staticmethod
    def _is_bi_partial_accum_depth_valid(problem: TuningProblem, block_k: int) -> bool:
        """Keep software partial-accum flush cadence identical across M for batch invariance."""
        layer = problem.layer_config
        if layer.a_dtype.num_bits >= 16 or layer.use_block_scaled_mma:
            return True
        scale_groups: list[int] = []
        if layer.is_group_input_scale and layer.input_scale_group_size:
            scale_groups.append(layer.input_scale_group_size)
        has_group_weight = (
            layer.is_group_weight_scale or layer.is_block_weight_scale
        ) and not layer.use_fused_e8m0_scale
        if has_group_weight and layer.weight_scale_group_size:
            scale_groups.append(layer.weight_scale_group_size)
        if not scale_groups:
            return True
        return block_k <= min(scale_groups)

    @staticmethod
    def _device_hw_specs(
        problem: TuningProblem,
        *,
        mma_type: str,
        compute_to_bw_scale: float = 1.0,
    ) -> tuple[float, float, float, float]:
        """Return (tc_macs_per_sm_clk, alu_ops_per_sm_clk, hbm_bytes_per_sm_clk, l2_bytes_per_sm_clk)."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        sm = device.sm_version
        a_dtype = layer.a_dtype
        a_bits = a_dtype.num_bits

        if sm >= 120:
            # SM120 / SM121 run FP16/BF16/FP8 FP32-accum at half rate; FP4 MXMMA runs full rate.
            is_half_rate = a_dtype.is_floating_point_type and a_bits >= 8 and not problem.use_f16_accum
            tc_base = 256.0 if is_half_rate else 512.0
        elif sm >= 100:
            tc_base = 4096.0 if mma_type == "umma" else 1024.0
        elif sm == 90:
            tc_base = (2048.0 if mma_type == "wgmma" else 1024.0) / max(1.0, compute_to_bw_scale)
        elif sm in (80, 87):
            tc_base = 1024.0
        else:
            # SM75 / SM86 / SM89 run float FP32-accum at half rate vs integer / FP16-accum.
            is_half_rate = a_dtype.is_floating_point_type and not problem.use_f16_accum
            tc_base = 256.0 if is_half_rate else 512.0

        tc_dtype_mult = 16.0 / a_bits
        f16_acc_boost = 1.15 if (problem.use_f16_accum and sm == 90) else 1.0
        # Hopper / Blackwell dropped native INT4 Tensor Cores (ptxas software emulation);
        # SM103 (B300) also runs warp-level INT8 MMA far below tcgen05 UMMA throughput.
        if sm >= 90 and a_dtype.is_integer_type and a_bits == 4:
            tc_macs = 100.0
        elif sm == 103 and mma_type != "umma" and a_dtype.is_integer_type and a_bits == 8:
            tc_macs = 280.0
        else:
            tc_macs = tc_base * tc_dtype_mult * f16_acc_boost
        # 32-bit SIMD ALU instructions (lop3/prmt/hsub2) unpack 32/a_bits elements per lane.
        alu_ops = 80.0 * (16.0 / a_bits)

        if device.memory_bandwidth_gbps > 0.0 and device.sm_clock_khz > 0:
            bw_per_sm = device.memory_bandwidth_gbps / device.num_sms
            clock_ghz = device.sm_clock_khz / 1_000_000.0
            hbm_bw = max(0.5, bw_per_sm / max(0.2, clock_ghz))
        else:
            fallback_bw = {
                75: 5.9,
                80: 13.4,
                86: 6.7,
                87: 12.0,
                89: 3.5,
                90: 26.0 if compute_to_bw_scale > 1.5 else 18.8,
                100: 25.5,
                103: 25.5,
                107: 25.5,
                110: 25.5,
                120: 3.5,
                121: 2.4,
            }
            hbm_bw = fallback_bw.get(sm, 10.0)

        l2_bw = min(64.0, max(32.0, 2.5 * hbm_bw))
        return tc_macs, alu_ops, hbm_bw, l2_bw

    @staticmethod
    def _estimate_dequant_ops_per_elem(problem: TuningProblem) -> float:
        """Estimate CUDA-core ALU instructions per weight element from dequant*.cuh paths."""
        layer = problem.layer_config
        a_dtype, b_dtype = layer.a_dtype, layer.b_dtype
        a_bits, b_bits = a_dtype.num_bits, b_dtype.num_bits
        if b_bits >= a_bits or layer.use_raw_weight or layer.use_block_scaled_mma:
            return 0.0

        if layer.use_native_dequant:
            # PTX cvt.rn.{f16x2,bf16x2}.{e2m1,e3m2,e2m3,e4m3,e5m2}x2 (FP6 still needs 6-bit unpacking).
            ops = 1.6 if b_bits == 6 else 0.7
        elif layer.use_fused_e8m0_scale:
            # fused_dequant_for_mxfp4: dp4a + 2x/4x prmt + lop3 (+ sign xor for INT8).
            ops = 2.6 if a_dtype.is_integer_type else 1.8
        else:
            # dequant_b3567 (3/5/6/7-bit) requires cross-word bit-stitching via get_quanted_value_group.
            unpack_ops = 0.0 if b_bits in (1, 2, 4, 8) else 1.3
            if b_dtype.is_floating_point_type and a_dtype.is_floating_point_type:
                conv_ops = 1.3
            elif a_dtype.is_integer_type:
                conv_ops = 1.6 if b_dtype.is_floating_point_type else 1.1
            else:
                mantissa_limit = a_dtype.mantissa_bits - (1 if layer.has_zero_point else 0)
                if a_bits == 16 and b_bits <= mantissa_limit:
                    conv_ops = 1.4  # uint_to_f16: lop3 + hsub2
                else:
                    # normalized_uint_to_fp (BF16 W8, FP8 W4A8, etc.): heavier with zero-point.
                    conv_ops = 3.4 if layer.has_zero_point else 2.1
            ops = unpack_ops + conv_ops

        if layer.is_group_weight_scale and not layer.use_fused_e8m0_scale:
            ops += 0.9 if a_bits == 16 else 1.2
            if layer.has_zero_point:
                ops += 0.5
            if 0 < layer.weight_scale_group_size <= 32:
                ops += 0.4
        elif layer.has_zero_point:
            ops += 0.4

        if layer.use_packed_k_layout:
            ops *= 0.80
        return ops

    @staticmethod
    def _stream_k_block_alignment(problem: TuningProblem, block_k: int) -> int:
        """Return Scheduler::kStreamKBlockAlignment (group-scale and block-scaled AS word boundary)."""
        layer = problem.layer_config
        max_group = max(layer.input_scale_group_size, layer.weight_scale_group_size, 1)
        as_blocks = max(1, (4 * layer.input_scale_group_size) // block_k) if layer.use_block_scaled_mma else 1
        return max(1, max_group // block_k, as_blocks)

    def _simulate_stream_k(self, problem: TuningProblem, config: dict) -> tuple[float, float, float]:
        """Mirror scheduler.cuh Stream-K work: return (eff_k_work, sk_iters, actual_slices)."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        _, _, bk = config["block_shape"]
        cta_group = config.get("umma_cta_group_size", 1)
        mc_a = config.get("multi_cast_size_a", 1) * cta_group
        mc_b = config.get("multi_cast_size_b", 1)
        cluster_size = mc_a * mc_b
        tiles, grid, _, _ = self._tile_geometry(problem, config)
        shape_k = layer.shape_k - layer.pad_shape_k
        k_iters = math.ceil(shape_k / bk)

        bpg = self._stream_k_block_alignment(problem, bk)
        sk_k_blocks = round_up(k_iters, bpg)
        tile_groups = tiles // cluster_size
        cta_groups = max(1, grid // cluster_size)

        stream_groups = tile_groups
        if tile_groups > cta_groups:
            stream_groups = tile_groups % cta_groups
            use_tma_c = bool(config.get("use_tma_c", False))
            if device.sm_version == 89 and not use_tma_c:
                should_merge = stream_groups * 2 <= cta_groups
            elif 100 <= device.sm_version < 110 and use_tma_c:
                should_merge = True
            else:
                should_merge = stream_groups * 10 <= cta_groups
            if stream_groups and should_merge:
                stream_groups += cta_groups

        dp_waves = (tile_groups - stream_groups) // cta_groups
        if stream_groups == 0:
            return float(dp_waves * k_iters), 0.0, 1.0

        min_slice = max(min(sk_k_blocks, 2), math.ceil((sk_k_blocks - 1) / 9))
        sk_iters = max(math.ceil(stream_groups * sk_k_blocks / cta_groups), min_slice)
        sk_iters = round_up(sk_iters, bpg)
        actual_slices = max(1.0, sk_k_blocks / max(1, sk_iters))
        return float(dp_waves * k_iters + sk_iters), float(sk_iters), actual_slices

    def _score_physical_cycles(
        self,
        problem: TuningProblem,
        config: dict,
        *,
        mma_type: str,
        eff_bm_tc: float,
        warps_m_dequant: int,
        tc_warp_eff: float,
        alu_warp_eff: float,
        mem_warp_eff: float,
        load_eff: float = 1.0,
        dequant_parallel_with_tc: bool = False,
        cta_group_tc_eff: float = 1.0,
        compute_to_bw_scale: float = 1.0,
        mem_lat_clk: float = 420.0,
        loop_overhead_clk: float = 45.0,
        extra_iter_clk: float = 0.0,
        iter_mult: float = 1.0,
        spill_excess: int = 0,
        math_warps: int = 4,
        sk_drain_mult: float = 1.35,
        sk_barrier_clk: float = 320.0,
        cta_slice_div: float = 1.0,
        epilogue_base_clk: float = 180.0,
        cold_fill_mult: float = 0.0,
    ) -> float:
        """Unified SM-clock-cycle Roofline + Dequant-ALU + Stream-K latency estimator."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        bm, bn, bk = config["block_shape"]
        ctas = config["num_ctas_per_sm"]
        stages = config["num_stages"]
        use_sk = bool(config["use_stream_k"])
        cta_group = config.get("umma_cta_group_size", 1)
        mc_a = config.get("multi_cast_size_a", 1) * cta_group
        mc_b = config.get("multi_cast_size_b", 1)
        cluster_size = mc_a * mc_b

        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        a_bits = layer.a_dtype.num_bits
        b_bits = layer.b_dtype.num_bits
        c_bytes = layer.c_dtype.num_bits / 8.0

        tiles, grid, waves, _ = self._tile_geometry(problem, config)
        k_iters = math.ceil(shape_k / bk)
        if use_sk:
            eff_k_work, sk_iters, actual_slices = self._simulate_stream_k(problem, config)
        else:
            actual_slices = 1.0
            sk_iters = float(k_iters)
            eff_k_work = float(waves * k_iters)

        active_ctas = ctas if use_sk else min(ctas, max(1, math.ceil(tiles / device.num_sms)))
        tc_macs, alu_ops, hbm_bw, l2_bw = self._device_hw_specs(
            problem, mma_type=mma_type, compute_to_bw_scale=compute_to_bw_scale
        )

        # 1. Tensor Core cycles per K-iteration on one SM.
        t_tc_clk = (active_ctas * eff_bm_tc * bn * bk / tc_macs) * tc_warp_eff * cta_group_tc_eff

        # 2. Weight dequantization CUDA-core ALU cycles (scales with bn*bk, independent of bm).
        dequant_ops = self._estimate_dequant_ops_per_elem(problem)
        dequant_elems = active_ctas * warps_m_dequant * bn * bk
        t_dequant_clk = (dequant_elems * dequant_ops) / max(1.0, alu_ops * alu_warp_eff)

        if dequant_parallel_with_tc:
            t_compute_clk = max(t_tc_clk, t_dequant_clk)
        else:
            t_compute_clk = max(t_tc_clk, t_dequant_clk) + 0.45 * min(t_tc_clk, t_dequant_clk)

        # 3. HBM / L2 / SMEM memory cycles per K-iteration on one SM.
        scale_bits = (
            layer.bs_dtype.num_bits / layer.weight_scale_group_size
            if layer.is_group_weight_scale and layer.weight_scale_group_size > 0
            else 0.0
        )
        zp_bits = (
            b_bits / layer.weight_scale_group_size
            if layer.has_zero_point and layer.is_group_weight_scale and layer.weight_scale_group_size > 0
            else 0.0
        )
        weight_bits = b_bits + scale_bits + zp_bits
        a_scale_bits = (
            layer.as_dtype.num_bits / layer.input_scale_group_size
            if layer.is_group_input_scale and layer.input_scale_group_size > 0
            else 0.0
        )

        m_tiles = math.ceil(problem.shape_m / bm)
        n_tiles = math.ceil(shape_n / bn)
        l2_bytes = device.l2_cache_size or 0
        weight_bytes = shape_n * shape_k * (weight_bits / 8.0)
        b_l2_miss = min(1.0, max(0.05, (weight_bytes / l2_bytes - 0.45) / 0.50)) if l2_bytes > 0 else 1.0
        a_bytes_total = problem.shape_m * shape_k * ((a_bits + a_scale_bits) / 8.0)
        a_l2_miss = min(1.0, max(0.05, (a_bytes_total / l2_bytes - 0.35) / 0.50)) if l2_bytes > 0 else 1.0

        # First pass over B (m_tiles == 1 decode) is always a cold HBM read; L2 only caches repeats.
        eff_b_miss = (1.0 + (m_tiles - 1) * b_l2_miss) / max(1, m_tiles)
        eff_a_miss = (1.0 + (n_tiles - 1) * a_l2_miss) / max(1, n_tiles)

        # Partial-chip launches gain modest extra per-SM HBM BW up to ~75% SM saturation.
        active_sms = float(device.num_sms) if use_sk else float(min(device.num_sms, max(1, tiles)))
        per_sm_hbm_bw = min(l2_bw, (device.num_sms * hbm_bw) / max(active_sms, 0.75 * device.num_sms))

        # Multicast shares A across N-peers (including 2-CTA UMMA) and B across M-peers;
        # in 2-CTA UMMA each CTA still loads its own bn*bk slice of B.
        a_share = 0.55 if mc_a > 1 else 1.0
        b_share = 0.58 if mc_b > 1 else 1.0
        b_bytes_cta = bn * bk * (weight_bits / 8.0) * b_share
        a_bytes_cta = bm * bk * ((a_bits + a_scale_bits) / 8.0) * a_share

        b_time_per_byte = eff_b_miss / per_sm_hbm_bw + (1.0 - eff_b_miss) / l2_bw
        a_time_per_byte = eff_a_miss / per_sm_hbm_bw + (1.0 - eff_a_miss) / l2_bw
        b_cta_mult = active_ctas * (0.94 if (active_ctas > 1 and m_tiles >= 2) else 1.0)
        t_b_clk = b_cta_mult * b_bytes_cta * b_time_per_byte
        t_a_clk = active_ctas * a_bytes_cta * a_time_per_byte
        t_smem_clk = active_ctas * (a_bytes_cta + b_bytes_cta) / 128.0
        t_mem_clk = max((t_b_clk + t_a_clk) * load_eff * mem_warp_eff, t_smem_clk)

        # 4. Per-CTA pipeline overlap & latency hiding, register spill, and per-iteration cycles.
        # Plain cp.async (SM80+, non-WS) with stages==2 calls wait_group<0>, serializing load and math;
        # SM75 double buffering and WarpSpec TMA mbarrier overlap 2-stage pipelines cleanly.
        is_ws_or_umma = bool(config.get("use_warp_spec", False)) or mma_type == "umma"
        if stages <= 2:
            overlap_loss = 0.0 if device.sm_version < 80 else (0.12 if is_ws_or_umma else 0.55)
        elif stages == 3:
            overlap_loss = 0.0 if device.sm_version < 80 else (0.04 if is_ws_or_umma else 0.14)
        else:
            overlap_loss = 0.0
        t_body_clk = max(t_compute_clk, t_mem_clk) + overlap_loss * min(t_compute_clk, t_mem_clk)
        per_cta_body_clk = t_body_clk / active_ctas
        stage_stall_clk = (
            max(0.0, (mem_lat_clk / math.sqrt(active_ctas)) - (stages - 1) * per_cta_body_clk)
            * 0.65
            * active_ctas
        )
        spill_clk = (
            ((spill_excess * 128.0 * max(1, math_warps)) / l2_bw + 3.0 * t_body_clk)
            if spill_excess > 0
            else 0.0
        )
        t_overhead_clk = loop_overhead_clk * active_ctas + stage_stall_clk + spill_clk + extra_iter_clk
        iter_clk = (t_body_clk + t_overhead_clk) * iter_mult

        # 5. Global HBM traffic floor prevents Stream-K from scaling past chip DRAM bandwidth.
        total_b_hbm = weight_bytes * (1.0 + (m_tiles - 1) * b_l2_miss)
        total_a_hbm = a_bytes_total * (1.0 + (n_tiles - 1) * a_l2_miss) / max(1, n_tiles)
        t_hbm_global_clk = (total_b_hbm + total_a_hbm) / (device.num_sms * hbm_bw)
        main_work_clk = max(eff_k_work * iter_clk, t_hbm_global_clk + eff_k_work * t_overhead_clk)

        # 6. Stream-K pipeline drain + L2 partial-sum fixup & atomic turnstile (same cycle unit).
        if use_sk and sk_iters > 0.0:
            eff_slices = (
                actual_slices
                if active_ctas == 1 or cta_slice_div <= 1.0
                else (1.0 + (actual_slices - 1.0) / cta_slice_div)
            )
            eff_stages = min(float(stages), max(4.0, sk_iters))
            base_iter_clk = iter_clk / active_ctas
            sk_drain_clk = sk_drain_mult * eff_stages * base_iter_clk
            partial_bytes = 2.0 * bm * bn * 4.0
            sk_fixup_clk = max(0.0, eff_slices - 1.0) * (
                sk_barrier_clk + 0.5 * mem_lat_clk + partial_bytes / 64.0
            )
        else:
            sk_drain_clk = 0.0
            sk_fixup_clk = 0.0

        # 7. Redundant DP CTA residency, cold fill, epilogue, and memory-weighted B-reuse tie-breaker.
        single_cta_grid = (device.num_sms // cluster_size) * cluster_size
        is_redundant_dp = not use_sk and tiles <= single_cta_grid and ctas > 1
        redundant_dp_clk = 0.35 * (ctas - 1) * main_work_clk if is_redundant_dp else 0.0
        cold_fill_clk = cold_fill_mult * (t_b_clk + t_a_clk) / active_ctas
        epilogue_clk = waves * (epilogue_base_clk + (bm * bn * c_bytes) / l2_bw + cold_fill_clk)
        mem_frac = min(1.0, t_mem_clk / max(1.0, t_body_clk))
        b_amp_clk = 0.14 * mem_frac * (total_b_hbm / (device.num_sms * hbm_bw))
        return main_work_clk + sk_drain_clk + sk_fixup_clk + redundant_dp_clk + epilogue_clk + b_amp_clk

    @staticmethod
    def _dynamic_block_m_candidates(
        problem: TuningProblem,
        block_n: int,
        *,
        min_bm: int,
        max_bm: int,
        align_fn: Callable[[int], int],
        ctas_options: Iterable[int] = (1,),
        cta_group: int = 1,
        anchors: Iterable[int] = (64, 128, 256),
        clean_steps: tuple[int, ...] = (8, 16, 24, 32, 48, 64, 80, 96, 128, 192, 256),
    ) -> list[int]:
        """Generate dimensionless M-tile candidates from SM-wave, padding, and steady-state geometry."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        n_groups = max(1, math.ceil(shape_n / (block_n * cta_group)))

        candidates: set[int] = set()

        def add_bm(raw_bm: int) -> None:
            clamped = min(max_bm, max(min_bm, align_fn(raw_bm)))
            candidates.add(clamped)

        # Tight cover and balanced full-M tile (eliminates padding cliffs on non-divisible M).
        full_m_blocks = math.ceil(shape_m / max_bm)
        add_bm(math.ceil(shape_m / full_m_blocks))
        if shape_m <= max_bm:
            add_bm(shape_m)
            for step in clean_steps:
                if min_bm <= step <= max_bm and step >= shape_m:
                    add_bm(step)
                    break

        # Exact 1-wave SM saturation M-tiles for each target CTA residency.
        for ctas in ctas_options:
            resident_groups = max(1, (device.num_sms // cta_group) * ctas)
            max_m_tiles_one_wave = max(1, resident_groups // n_groups)
            ideal_one_wave = math.ceil(shape_m / max_m_tiles_one_wave)
            add_bm(ideal_one_wave)
            upper_neighbor = min(max_bm, max(ideal_one_wave * 2, min_bm * 2))
            for step in clean_steps:
                is_in_window = ideal_one_wave // 2 <= step <= upper_neighbor
                if is_in_window and step <= max(shape_m, min_bm * 2):
                    add_bm(step)

        # Balanced 2-way / 4-way splits and steady-state anchors.
        if shape_m >= min_bm * 2:
            for divisor in (2, 4):
                split_m = math.ceil(shape_m / (full_m_blocks * divisor))
                if split_m >= min_bm:
                    add_bm(split_m)
        for anchor in anchors:
            if min_bm <= anchor <= max_bm and anchor <= max(shape_m, 64):
                add_bm(anchor)

        return sorted(candidates)

    def _select_diverse_top_k(
        self,
        scored_configs: list[tuple[float, dict]],
        *,
        regime_key_fn: Callable[[dict], tuple],
        axis_fn: Callable[[dict], object] | None = None,
        top_k: int | None = None,
        diverse_prefix: int = 4,
        axis_ratio_limit: float = 1.35,
    ) -> list[dict]:
        """Select lowest-cost configs while keeping key paradigm diversity inside the racing prefix."""
        if not scored_configs:
            return []
        limit = self.max_candidates if top_k is None else top_k
        ranked = sorted(scored_configs, key=lambda item: item[0])

        selected: list[dict] = []
        selected_keys: set[tuple] = set()
        used_regimes: set[tuple] = set()

        def try_add(cfg: dict, *, track_regime: bool = True) -> bool:
            cfg_key = self._config_key(cfg)
            if cfg_key in selected_keys:
                return False
            selected_keys.add(cfg_key)
            selected.append(cfg)
            if track_regime:
                used_regimes.add(regime_key_fn(cfg))
            return True

        def diversity_tags(cfg: dict) -> tuple[tuple[str, object, float], ...]:
            bm, bn, bk = cfg["block_shape"]
            mode = "WS" if cfg.get("use_warp_spec") else ("TM" if cfg.get("use_tma") else "PL")
            is_multi = cfg["num_ctas_per_sm"] > 1 or cfg.get("umma_cta_group_size", 1) > 1
            tags: list[tuple[str, object, float]] = [
                ("sk", bool(cfg["use_stream_k"]), 0.11),
                ("bk", bk, 0.11),
                ("cta", is_multi, 0.09),
                ("mode", mode, 0.07),
                ("bn", bn, 0.06),
                ("bm", bm, 0.05),
            ]
            if axis_fn is not None:
                tags.append(("axis", axis_fn(cfg), 0.06))
            return tuple(tags)

        feature_counts: dict[tuple[str, object], int] = {}

        def record_features(cfg: dict) -> None:
            for name, val, _ in diversity_tags(cfg):
                key = (name, val)
                feature_counts[key] = feature_counts.get(key, 0) + 1

        best_score, best_cfg = ranked[0]
        try_add(best_cfg)
        record_features(best_cfg)

        # Greedily fill slots 2..diverse_prefix by balancing raw score against structural overlap.
        # Keeps Top-1 untouched while preventing Top-4 from repeating the same (SK/DP, bk, cta, mode).
        prefix_pool = ranked[1 : min(len(ranked), max(64, limit * 4))]
        while len(selected) < diverse_prefix:
            slot_scale = 0.70 if len(selected) == 1 else 1.0
            best_choice: tuple[float, dict] | None = None
            for score, cfg in prefix_pool:
                if score > best_score * axis_ratio_limit:
                    break
                if self._config_key(cfg) in selected_keys or regime_key_fn(cfg) in used_regimes:
                    continue
                overlap = sum(
                    weight * min(2, feature_counts.get((name, val), 0))
                    for name, val, weight in diversity_tags(cfg)
                )
                eff_score = score * (1.0 + slot_scale * overlap)
                if best_choice is None or eff_score < best_choice[0]:
                    best_choice = (eff_score, cfg)
            if best_choice is None:
                break
            try_add(best_choice[1])
            record_features(best_choice[1])

        # Fill any remaining prefix slots (distinct regimes) and tail slots up to limit by raw score.
        for _, cfg in ranked[1:]:
            if len(selected) >= diverse_prefix:
                break
            if regime_key_fn(cfg) not in used_regimes:
                try_add(cfg)

        for _, cfg in ranked[1:]:
            if len(selected) >= limit:
                break
            try_add(cfg, track_regime=False)

        return selected[:limit]

    def _get_schedules(
        self, problem: TuningProblem, config: dict, *, prefer_dp: bool = False
    ) -> tuple[bool, ...]:
        if self._disallows_stream_k(problem, config):
            return (False,)
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        _, _, depth = config["block_shape"]
        stages = config["num_stages"]
        tiles, grid, waves, _ = self._tile_geometry(problem, config)
        shape_k = layer.shape_k - layer.pad_shape_k
        effective_k = self._effective_k(problem)
        k_iters = math.ceil(shape_k / depth)

        is_int4 = layer.a_dtype == dtypes.int4
        bpg = self._stream_k_block_alignment(problem, depth)
        is_int4_k_rich = is_int4 and k_iters >= 16
        min_sk_k = 512 if is_int4 else 1024
        max_sk_waves = 8 if (is_int4_k_rich or effective_k >= 2048) else 5
        has_enough_k = effective_k >= min_sk_k and k_iters >= max(4, 2 * bpg)
        if not has_enough_k or tiles % max(1, grid) == 0 or waves >= max_sk_waves:
            return (False,)

        eff_sk_work, sk_iters, _ = self._simulate_stream_k(problem, config)
        can_amortize = sk_iters > 0 and eff_sk_work + min(stages, 4) < waves * k_iters
        sk_fill_limit = (
            (0.80 if waves == 1 else 0.85)
            if (effective_k >= 4096 or is_int4_k_rich)
            else (0.60 if waves == 1 else 0.75)
        )
        sm_saturation_target = grid if is_int4_k_rich else device.num_sms
        is_dp_sm_saturated = (
            self.guard_dp_sm_saturated
            and waves == 1
            and tiles >= 0.75 * sm_saturation_target
            and k_iters < 64
        )
        use_sk = not is_dp_sm_saturated and (tiles / (waves * max(1, grid)) < sk_fill_limit) and can_amortize
        if prefer_dp:
            use_sk = False
        return (use_sk, not use_sk)

    @staticmethod
    def _config_key(config: dict) -> tuple:
        return (
            config.get("mma_type", "mma"),
            config["block_shape"],
            config["warp_shape"],
            config["num_ctas_per_sm"],
            config["num_stages"],
            config.get("producer_stage_unroll", config["num_stages"]),
            config.get("consumer_stage_unroll", config["num_stages"]),
            config["use_stream_k"],
            config["num_sms"],
            config["output_chunk_rows"],
            config["evict_weights_first"],
            config["raster_group_m"],
            config.get("use_tma", False),
            config.get("use_tma_a", config.get("use_tma", False)),
            config.get("use_tma_as", False),
            config.get("use_tma_c", False),
            config.get("use_warp_spec", False),
            config.get("producer_registers", 0),
            config.get("smem_reuse_mode", "none"),
            config.get("multi_cast_size_a", 1),
            config.get("multi_cast_size_b", 1),
            config.get("wgmma_split_issue_wait", False),
            config.get("wgmma_use_late_as", False),
            config.get("umma_cta_group_size", 1),
            config.get("umma_num_dequant_warpgroups", 1),
        )


class TmaMmaStrategy(BaseMmaStrategy):
    """Shared TMA + WarpSpec + Multicast MMA base for Hopper (SM90) and Blackwell (SM10x)."""

    evict_l2_ratio: float = 0.30
    guard_dp_sm_saturated: bool = True

    use_multicast: bool = True
    allow_bm8_int8: bool = False
    ws_reuse_order: tuple[str, ...] = ("none", "last_stage", "all_stages")

    @staticmethod
    def _has_supported_dtypes_and_scales(problem: TuningProblem) -> bool:
        layer = problem.layer_config
        if layer.use_packed_k_layout or layer.use_block_scaled_mma:
            return False

        is_a16 = layer.a_dtype in (dtypes.float16, dtypes.bfloat16) and layer.b_dtype.num_bits <= 8
        if is_a16:
            return not layer.is_block_weight_scale and not layer.is_group_input_scale

        if layer.has_zero_point and layer.is_fp_zero_point:
            return False

        if layer.a_dtype == dtypes.int4:
            if not layer.b_dtype.is_integer_type or layer.b_dtype.num_bits > 4:
                return False
            if layer.b_dtype.num_bits == 4 and layer.b_dtype != dtypes.int4:
                return False
            if layer.b_dtype.num_bits < 4 and layer.b_dtype.is_signed:
                return False
            has_invalid_group = (
                bool(layer.input_scale_group_size) and layer.input_scale_group_size < 64
            ) or (bool(layer.weight_scale_group_size) and layer.weight_scale_group_size < 64)
            if has_invalid_group:
                return False
            if layer.is_block_weight_scale:
                has_matching_gs = (
                    not layer.is_group_input_scale
                    or layer.input_scale_group_size == layer.weight_scale_group_size
                )
                return not layer.has_zero_point and layer.weight_scale_group_size_n >= 64 and has_matching_gs
            return layer.shape_n >= 64 or not layer.is_group_weight_scale

        if layer.is_block_weight_scale or layer.is_group_input_scale:
            return False

        is_int8 = layer.a_dtype == dtypes.int8 and layer.b_dtype.num_bits <= 8
        if not is_int8:
            return False
        has_valid_b_fp = (
            not layer.b_dtype.is_floating_point_type
            or layer.b_dtype.exponent_bits == 0
            or bool(layer.use_fused_e8m0_scale)
        )
        return has_valid_b_fp and (not layer.is_group_weight_scale or bool(layer.use_fused_e8m0_scale))

    @staticmethod
    def _has_supported_accum(problem: TuningProblem) -> bool:
        return not problem.use_f16_accum or problem.layer_config.a_dtype == dtypes.float16

    def _min_block_m(self, problem: TuningProblem) -> int:
        is_int8 = problem.layer_config.a_dtype == dtypes.int8
        return 8 if (not is_int8 or self.allow_bm8_int8) else 16

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_dense_device_match(problem, batch_invariant=False)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
        )

    def propose(self, problem: TuningProblem) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        yield from self._propose_scheme_c(problem, batch_invariant=False)

    def _fits_config(self, problem: TuningProblem, config: dict) -> bool:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        block, warp = config["block_shape"], config["warp_shape"]
        if any(b % w != 0 for b, w in zip(block, warp, strict=True)):
            return False
        if layer.shape_k % block[2] != 0 or layer.shape_n % block[1] != 0:
            return False

        if not self._is_depth_aligned_to_scales(problem, block[2]):
            return False
        has_group_weight = layer.is_group_weight_scale and not layer.use_fused_e8m0_scale
        if layer.a_dtype.num_bits < 16 and has_group_weight and block[1] < 64:
            return False

        k_scale = self._k_scale(problem)
        min_warp_n = 32 if layer.a_dtype.num_bits == 16 else 16
        if warp[0] % 8 != 0 or warp[1] < min_warp_n or warp[1] > 64 or warp[2] < 32 * k_scale:
            return False
        if config["num_stages"] < 2:
            return False

        mc_a = config.get("multi_cast_size_a", 1)
        mc_b = config.get("multi_cast_size_b", 1)
        if mc_a > 1 and mc_b > 1:
            return False
        if mc_a > 1:
            shape_n = layer.shape_n - layer.pad_shape_n
            is_valid_mc_a = (
                bool(config.get("use_warp_spec", False))
                and bool(config.get("use_tma", False))
                and layer.shape_n % (block[1] * mc_a) == 0
                and shape_n % (block[1] * mc_a) == 0
                and device.num_sms >= mc_a
            )
            if not is_valid_mc_a:
                return False
        if mc_b > 1:
            is_valid_mc_b = (
                bool(config.get("use_warp_spec", False))
                and bool(config.get("use_tma", False))
                and math.ceil(problem.shape_m / block[0]) >= mc_b
                and device.num_sms >= mc_b
            )
            if not is_valid_mc_b:
                return False

        accum_div = 64 if problem.use_f16_accum else 32
        accum_regs = ((warp[0] * warp[1]) // accum_div) * (2 if self._has_partial_accum(problem) else 1)
        if accum_regs > 128:
            return False

        return self._fits_tuning_resources(problem, config)

    def _make_plain_tile(
        self,
        problem: TuningProblem,
        *,
        bm: int,
        bn: int,
        bk: int,
        wm: int,
        wn: int,
        wk: int,
        ctas: int,
        use_tma: bool = False,
    ) -> dict | None:
        layer = problem.layer_config
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
            return None
        if bm % wm != 0 or bn % wn != 0 or bk % wk != 0:
            return None

        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stages = max(2, min(8, max(2, k_iters // 2) if k_iters <= 8 else k_iters))
        evict_weights = self._default_evict_weights(problem, bm)
        tma_fields: dict = {}
        if use_tma:
            tma_fields = {"use_tma": True, "use_tma_c": False, "smem_reuse_mode": "all_stages"}
            if layer.is_group_input_scale:
                tma_fields["use_tma_as"] = bool(problem.use_m_major_input_scale)

        for cur_stg in range(top_stages, 1, -1):
            cfg = {
                "mma_type": "mma",
                "block_shape": (bm, bn, bk),
                "warp_shape": (wm, wn, wk),
                "num_ctas_per_sm": ctas,
                "num_stages": cur_stg,
                "output_chunk_rows": 0,
                "evict_weights_first": evict_weights,
                "raster_group_m": 1,
                "producer_stage_unroll": cur_stg,
                "consumer_stage_unroll": cur_stg,
            } | tma_fields
            if self._fits_config(problem, cfg):
                return cfg | {"raster_group_m": None}
        return None

    def _make_ws_tile(
        self,
        problem: TuningProblem,
        *,
        bm: int,
        bn: int,
        bk: int,
        wm: int,
        wn: int,
        wk: int,
        ctas: int,
        multi_cast_b: int = 1,
    ) -> dict | None:
        layer = problem.layer_config
        if layer.shape_n % bn != 0 or layer.shape_k % bk != 0:
            return None
        if bm % wm != 0 or bn % wn != 0 or bk % wk != 0:
            return None

        is_low_bit = layer.a_dtype.num_bits < 16
        k_iters = math.ceil((layer.shape_k - layer.pad_shape_k) / bk)
        top_stages = max(2, min(8, k_iters))
        evict_weights = False if multi_cast_b > 1 else self._default_evict_weights(problem, bm)
        tma_c_order = (True, False) if (wk == bk and bm >= 32) else (False,)
        tma_as_fields = (
            {"use_tma_as": bool(problem.use_m_major_input_scale)} if layer.is_group_input_scale else {}
        )
        producer_regs = 24 if ctas >= 2 else (40 if is_low_bit else 32)
        reuse_order = ("none", "last_stage", "all_stages") if bm >= 192 else self.ws_reuse_order
        overlap_modes = tuple(mode for mode in reuse_order if mode != "all_stages")
        min_overlap_stages = min(top_stages, 3 if bk >= 128 * self._k_scale(problem) else 4)

        def build_ws(cur_tma_c: bool, cur_stg: int, reuse: str, chunk: int) -> dict | None:
            cfg = {
                "mma_type": "mma",
                "block_shape": (bm, bn, bk),
                "warp_shape": (wm, wn, wk),
                "num_ctas_per_sm": ctas,
                "num_stages": cur_stg,
                "output_chunk_rows": chunk,
                "evict_weights_first": evict_weights,
                "raster_group_m": 1,
                "producer_stage_unroll": 1,
                "consumer_stage_unroll": cur_stg,
                "use_tma": True,
                "use_tma_c": cur_tma_c,
                "use_warp_spec": True,
                "producer_registers": producer_regs,
                "smem_reuse_mode": reuse,
                "multi_cast_size_a": 1,
                "multi_cast_size_b": multi_cast_b,
            } | tma_as_fields
            return cfg | {"raster_group_m": None} if self._fits_config(problem, cfg) else None

        for cur_tma_c in tma_c_order:
            for reuse in overlap_modes:
                chunks = (0, 64) if (reuse == "none" and bm >= 128) else (0,)
                for chunk in chunks:
                    for cur_stg in range(top_stages, min_overlap_stages - 1, -1):
                        fitted = build_ws(cur_tma_c, cur_stg, reuse, chunk)
                        if fitted is not None:
                            return fitted
            for reuse in ("all_stages", "last_stage", "none"):
                for cur_stg in range(top_stages, 1, -1):
                    fitted = build_ws(cur_tma_c, cur_stg, reuse, 0)
                    if fitted is not None:
                        return fitted
        return None

    @staticmethod
    def _has_partial_accum(problem: TuningProblem) -> bool:
        layer = problem.layer_config
        if layer.a_dtype.num_bits >= 16:
            return False
        has_group_weight = (
            layer.is_group_weight_scale or layer.is_block_weight_scale
        ) and not layer.use_fused_e8m0_scale
        return bool(layer.is_group_input_scale or has_group_weight)

    def _score_config(self, problem: TuningProblem, config: dict) -> float:
        """Physical SM-cycle latency estimator for SM90/SM10x TMA MMA."""
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        bm, bn, bk = config["block_shape"]
        wm, wn, wk = config["warp_shape"]
        ctas = config["num_ctas_per_sm"]
        use_ws = bool(config.get("use_warp_spec", False))
        use_tma = bool(config.get("use_tma", False))
        use_sk = bool(config["use_stream_k"])
        mc_b = config.get("multi_cast_size_b", 1)

        a_bits = layer.a_dtype.num_bits
        b_bits = layer.b_dtype.num_bits
        k_scale = self._k_scale(problem)
        k_ratio = bk / (32.0 * k_scale)
        is_native = a_bits == b_bits
        has_partial = self._has_partial_accum(problem)

        warps_m = bm // wm
        math_warps = warps_m * (bn // wn) * (bk // wk)
        tiles, _, _, _ = self._tile_geometry(problem, config)
        active_ctas = ctas if use_sk else min(ctas, max(1, math.ceil(tiles / device.num_sms)))
        total_math_warps = math_warps * active_ctas

        per_cta_eff = 1.85 if math_warps < 4 else 1.0
        sched_eff = per_cta_eff * (
            1.0 if total_math_warps >= 8 else (1.14 if total_math_warps >= 4 else 1.35)
        )
        is_decode_ws = use_ws and (
            bm <= 16 or (bn == 64 and math_warps <= 4) or (not is_native and (bm <= 32 or math_warps <= 4))
        )
        tc_warp_eff = sched_eff * (1.12 if is_decode_ws else (0.90 if use_ws else 1.0))
        alu_warp_eff = min(1.0, total_math_warps / 4.0) / per_cta_eff
        load_eff = (1.15 if is_decode_ws else 0.82) if use_ws else (0.94 if use_tma else 1.0)

        extra_iter_clk = 0.0
        if has_partial and bk > 64 * k_scale:
            extra_iter_clk += 140.0 * (bk / (64.0 * k_scale) - 1.0)
        if a_bits == 16 and wk >= 256:
            extra_iter_clk += 90.0
        if not is_native and k_ratio >= 4.0 and bm * bn >= 64 * 128:
            extra_iter_clk += 80.0
        if is_decode_ws:
            extra_iter_clk += 95.0
        if mc_b > 1:
            extra_iter_clk += 35.0

        upper_name = device.name.upper()
        is_h20 = device.sm_version == 90 and "H20" in upper_name and "H200" not in upper_name
        epilogue_base = (520.0 if is_decode_ws else 240.0) if use_ws else (160.0 if use_tma else 110.0)
        warps_k = bk // wk
        sk_barrier = 360.0 + (260.0 if warps_k >= 4 else 0.0)
        return self._score_physical_cycles(
            problem,
            config,
            mma_type="mma",
            eff_bm_tc=float(max(bm, 16)),
            warps_m_dequant=warps_m,
            tc_warp_eff=tc_warp_eff,
            alu_warp_eff=alu_warp_eff,
            mem_warp_eff=sched_eff,
            load_eff=load_eff,
            compute_to_bw_scale=2.2 if is_h20 else 1.0,
            mem_lat_clk=460.0,
            loop_overhead_clk=95.0,
            extra_iter_clk=extra_iter_clk,
            spill_excess=self._mma_spill_excess(problem, config, has_partial=has_partial),
            math_warps=math_warps,
            sk_drain_mult=1.50,
            sk_barrier_clk=sk_barrier,
            epilogue_base_clk=epilogue_base,
        )

    def _propose_scheme_c(self, problem: TuningProblem, *, batch_invariant: bool) -> Iterator[dict]:
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        shape_m = problem.shape_m
        shape_n = layer.shape_n - layer.pad_shape_n
        a_bits = layer.a_dtype.num_bits
        is_int4 = layer.a_dtype == dtypes.int4
        is_int8 = layer.a_dtype == dtypes.int8
        k_scale = self._k_scale(problem)
        base_k = 32 * k_scale
        min_bm = self._min_block_m(problem)
        has_partial = self._has_partial_accum(problem)

        if is_int4:
            raw_bks: tuple[int, ...] = (
                (base_k, 2 * base_k, 4 * base_k) if shape_m <= 48 else (base_k, 2 * base_k)
            )
        elif a_bits == 16:
            raw_bks = (2 * base_k, 4 * base_k, 8 * base_k) if shape_m <= 256 else (2 * base_k, 4 * base_k)
        else:
            raw_bks = (
                (base_k, 2 * base_k, 4 * base_k, 8 * base_k)
                if shape_m <= 32
                else (base_k, 2 * base_k, 4 * base_k)
            )
        bks = [
            bk
            for bk in raw_bks
            if layer.shape_k % bk == 0
            and self._is_depth_aligned_to_scales(problem, bk)
            and (not batch_invariant or self._is_bi_partial_accum_depth_valid(problem, bk))
        ]
        if not bks and layer.shape_k % base_k == 0 and self._is_depth_aligned_to_scales(problem, base_k):
            if not batch_invariant or self._is_bi_partial_accum_depth_valid(problem, base_k):
                bks = [base_k]
        if not bks:
            return

        max_bm = 64 if is_int4 else (256 if (shape_m >= 256 or problem.use_f16_accum) else 128)
        anchors: tuple[int, ...] = (
            (16, 32, 48, 64)
            if is_int4
            else ((64, 96, 128, 192, 256) if max_bm == 256 else (32, 48, 64, 96, 128))
        )

        def align_bm(rows: int) -> int:
            if rows > 128:
                return min(max_bm, round_up(rows, 64))
            step = 16 if (rows >= 16 or min_bm >= 16) else 8
            return min(max_bm, max(min_bm, round_up(rows, step)))

        pool: list[dict] = []
        seen_keys: set[tuple] = set()

        def push_tile(tile: dict | None) -> None:
            if tile is None:
                return
            if (
                tile["num_ctas_per_sm"] >= 2
                and self._mma_spill_excess(problem, tile, has_partial=has_partial) > 0
            ):
                return
            schedules = (False,) if batch_invariant else self._get_schedules(problem, tile)
            for use_sk in schedules:
                cfg = self._apply_schedule(problem, tile, use_sk)
                key = self._config_key(cfg)
                if key not in seen_keys:
                    seen_keys.add(key)
                    pool.append(cfg)

        allow_plain_tma = is_int4 or (is_int8 and bool(layer.use_flat_weight) and shape_n >= 4096)
        for bn in (64, 128, 256):
            if layer.shape_n % bn != 0:
                continue
            if shape_m <= 16 and bn == 256 and math.ceil(shape_n / 128) < int(0.75 * device.num_sms):
                continue
            block_ms = self._dynamic_block_m_candidates(
                problem,
                bn,
                min_bm=min_bm,
                max_bm=max_bm,
                align_fn=align_bm,
                ctas_options=(1, 2),
                anchors=anchors,
                clean_steps=(8, 16, 32, 48, 64, 80, 96, 128, 192, 256),
            )
            if not batch_invariant and shape_m <= 37 and bn <= 128 and min_bm not in block_ms:
                block_ms = [min_bm, *block_ms]
            for bm in block_ms:
                for bk in bks:
                    if a_bits == 16 and bk >= 8 * base_k and (bm > 48 or (shape_m > 48 and bn > 64)):
                        continue
                    if is_int4 and bk >= 4 * base_k and (bm > 32 or bn > 128):
                        continue
                    if a_bits == 8 and bk >= 8 * base_k and (bm > 32 or bn > 64):
                        continue
                    half_k = bk // 2
                    can_split_k = not batch_invariant and half_k >= base_k

                    # 1. Plain MMA (and Plain+TMA for flat INT8 / INT4)
                    if bm <= 128:
                        wm_plain = 64 if bm == 128 else bm
                        plain_warps: list[tuple[int, int, int]] = []
                        if bn == 256:
                            plain_warps.append((wm_plain, 64, bk))
                            if is_int4:
                                plain_warps.append((wm_plain, 32, bk))
                        elif bn == 128:
                            plain_warps.extend([(wm_plain, 32, bk), (wm_plain, 64, bk)])
                            if a_bits < 16 and bm <= 64:
                                plain_warps.append((wm_plain, 16, bk))
                            if can_split_k and bm <= 32:
                                plain_warps.extend([(wm_plain, 64, half_k), (wm_plain, 32, half_k)])
                                if is_int4 and bk >= 4 * base_k:
                                    plain_warps.append((wm_plain, 32, base_k))
                        else:  # bn == 64
                            plain_warps.append((wm_plain, 32, bk))
                            if a_bits < 16:
                                plain_warps.append((wm_plain, 16, bk))
                            if can_split_k:
                                if a_bits < 16:
                                    plain_warps.append((wm_plain, 16, half_k))
                                plain_warps.extend(
                                    [(wm_plain, 64, base_k), (wm_plain, 32, half_k), (wm_plain, 64, half_k)]
                                )

                        if bm <= 48 and bn <= 128:
                            plain_ctas: tuple[int, ...] = (1, 2, 3, 4)
                        elif bm <= 64 and bn <= 128:
                            plain_ctas = (1, 2, 3)
                        else:
                            plain_ctas = (1, 2)

                        tma_opts = (False, True) if (allow_plain_tma and bm <= 64) else (False,)
                        for use_tma in tma_opts:
                            for wm, wn, wk in dict.fromkeys(plain_warps):
                                if use_tma and wk != bk:
                                    continue
                                for ctas in plain_ctas:
                                    push_tile(
                                        self._make_plain_tile(
                                            problem,
                                            bm=bm,
                                            bn=bn,
                                            bk=bk,
                                            wm=wm,
                                            wn=wn,
                                            wk=wk,
                                            ctas=ctas,
                                            use_tma=use_tma,
                                        )
                                    )

                    # 2. Warp-Specialized TMA MMA (math_warps must be a multiple of 4)
                    ws_warps: list[tuple[int, int, int]] = []
                    if bn == 256:
                        if bm >= 192:
                            ws_warps.append((bm // 2, 64, bk))
                        elif bm == 128:
                            ws_warps.extend([(64, 64, bk), (128, 32, bk)])
                        else:
                            ws_warps.extend([(bm, 32, bk), (bm, 64, bk)])
                    elif bn == 128:
                        if bm >= 192:
                            ws_warps.append((bm // 2, 32, bk))
                        elif bm == 128:
                            ws_warps.extend([(128, 32, bk), (64, 32, bk)])
                            if a_bits < 16:
                                ws_warps.append((128, 16, bk))
                        else:
                            ws_warps.append((bm, 32, bk))
                            if a_bits < 16:
                                ws_warps.append((bm, 16, bk))
                            if can_split_k and bm <= 32 and bk >= 4 * base_k:
                                ws_warps.append((bm, 32, half_k))
                    else:  # bn == 64
                        if a_bits < 16:
                            ws_warps.append((bm, 16, bk))
                        elif bm >= 64 and bm % 16 == 0:
                            ws_warps.append((bm // 2, 32, bk))

                    ws_ctas: tuple[int, ...] = (1, 2) if (bm <= 128 and (bn <= 128 or is_int4)) else (1,)
                    allow_mc_b = (
                        not batch_invariant
                        and self.use_multicast
                        and shape_m >= 256
                        and bm >= 128
                        and bn >= 128
                        and shape_n >= 4096
                    )
                    for wm, wn, wk in dict.fromkeys(ws_warps):
                        for ctas in ws_ctas:
                            push_tile(
                                self._make_ws_tile(
                                    problem, bm=bm, bn=bn, bk=bk, wm=wm, wn=wn, wk=wk, ctas=ctas
                                )
                            )
                            if allow_mc_b and ctas == 1:
                                push_tile(
                                    self._make_ws_tile(
                                        problem,
                                        bm=bm,
                                        bn=bn,
                                        bk=bk,
                                        wm=wm,
                                        wn=wn,
                                        wk=wk,
                                        ctas=1,
                                        multi_cast_b=2,
                                    )
                                )

        if not pool:
            return
        scored = [(self._score_config(problem, cfg), cfg) for cfg in pool]
        axis_fn = (
            (lambda cfg: (bool(cfg.get("use_warp_spec", False)), cfg["block_shape"][1] >= 128))
            if batch_invariant
            else (lambda cfg: (bool(cfg.get("use_warp_spec", False)), bool(cfg["use_stream_k"])))
        )

        def regime_key(cfg: dict) -> tuple:
            tiles, _, _, _ = self._tile_geometry(problem, cfg)
            eff_cta = cfg["num_ctas_per_sm"] if (cfg["use_stream_k"] or tiles > device.num_sms) else 1
            return (
                bool(cfg.get("use_warp_spec", False)),
                bool(cfg.get("use_tma", False)),
                bool(cfg["use_stream_k"]),
                cfg["block_shape"],
                eff_cta,
            )

        ranked = self._select_diverse_top_k(
            scored,
            regime_key_fn=regime_key,
            axis_fn=axis_fn,
            top_k=self.max_candidates,
            diverse_prefix=4,
            axis_ratio_limit=1.40,
        )
        yield from ranked

    def refine(self, problem: TuningProblem, config: dict) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        layer, device = problem.layer_config, problem.device
        assert device.num_sms is not None
        block_m, block_n, block_k = config["block_shape"]
        _, _, warp_k = config["warp_shape"]
        shape_n = layer.shape_n - layer.pad_shape_n
        shape_k = layer.shape_k - layer.pad_shape_k
        cta_group = config.get("umma_cta_group_size", 1)
        mc_a = config.get("multi_cast_size_a", 1) * cta_group
        mc_b = config.get("multi_cast_size_b", 1)
        cluster_size = mc_a * mc_b
        m_tiles = math.ceil(problem.shape_m / block_m)
        n_tiles = math.ceil(shape_n / block_n)
        m_groups = math.ceil(problem.shape_m / (block_m * mc_b))
        n_groups = math.ceil(shape_n / (block_n * mc_a))
        k_iters = math.ceil(shape_k / block_k)
        is_ws = bool(config.get("use_warp_spec", False))
        seen = {self._config_key(config)}

        def valid(candidate: dict) -> dict | None:
            key = self._config_key(candidate)
            if key in seen or not self._fits_config(problem, candidate):
                return None
            seen.add(key)
            return candidate

        if not problem.use_batch_invariant and self._can_flip_stream_k_in_refine(problem, config):
            flipped = valid(self._apply_schedule(problem, config, not config["use_stream_k"]))
            if flipped is not None:
                yield flipped

        max_stages = min(8, max(2, k_iters))
        for delta in (1, -1):
            next_stages = config["num_stages"] + delta
            if 2 <= next_stages <= max_stages:
                prod_unroll = 1 if is_ws else next_stages
                staged = valid(
                    config
                    | {
                        "num_stages": next_stages,
                        "producer_stage_unroll": prod_unroll,
                        "consumer_stage_unroll": next_stages,
                    }
                )
                if staged is not None:
                    yield staged

        if not is_ws:
            for delta in (1, -1):
                next_ctas = config["num_ctas_per_sm"] + delta
                if 1 <= next_ctas <= 4:
                    resized = valid(
                        self._apply_schedule(
                            problem, config | {"num_ctas_per_sm": next_ctas}, config["use_stream_k"]
                        )
                    )
                    if resized is not None:
                        yield resized
        else:
            cur_tma_c = bool(config.get("use_tma_c", False))
            if warp_k == block_k and (not cur_tma_c or problem.shape_m <= 256):
                tma_c_flipped = valid(config | {"use_tma_c": not cur_tma_c})
                if tma_c_flipped is not None:
                    yield tma_c_flipped

            cur_reuse = config.get("smem_reuse_mode", "all_stages")
            alt_reuse = "last_stage" if cur_reuse == "none" else "none"
            chunk_options = (0, 64) if (alt_reuse == "none" and block_m >= 128) else (0,)
            cur_stg = config["num_stages"]
            stage_options = (
                (cur_stg, cur_stg - 1) if alt_reuse == "none" else (min(max_stages, cur_stg + 1), cur_stg)
            )
            found_reuse = False
            for next_stg in dict.fromkeys(stage_options):
                if next_stg < 3:
                    continue
                for chunk in chunk_options:
                    reused = valid(
                        config
                        | {
                            "smem_reuse_mode": alt_reuse,
                            "output_chunk_rows": chunk,
                            "num_stages": next_stg,
                            "producer_stage_unroll": 1,
                            "consumer_stage_unroll": next_stg,
                        }
                    )
                    if reused is not None:
                        yield reused
                        found_reuse = True
                        break
                if found_reuse:
                    break

            can_try_multicast = (
                not problem.use_batch_invariant
                and self.use_multicast
                and (
                    cluster_size > 1 or (problem.shape_m >= 1024 and m_tiles * n_tiles >= 2 * device.num_sms)
                )
            )
            if can_try_multicast:
                mc_options: list[tuple[int, int]] = []
                if mc_a == 1 and mc_b == 1:
                    if m_tiles >= 2:
                        mc_options.append((1, 2))
                    if shape_n % (block_n * 2) == 0:
                        mc_options.append((2, 1))
                else:
                    mc_options.append((1, 1))
                    if mc_a > 1 and m_tiles >= 2:
                        mc_options.append((1, 2))
                    elif mc_b > 1 and shape_n % (block_n * 2) == 0:
                        mc_options.append((2, 1))
                for next_mc_a, next_mc_b in mc_options:
                    mc_base = config | {
                        "multi_cast_size_a": next_mc_a,
                        "multi_cast_size_b": next_mc_b,
                        "raster_group_m": None,
                    }
                    mc_cfg = valid(self._apply_schedule(problem, mc_base, config["use_stream_k"]))
                    if mc_cfg is not None:
                        yield mc_cfg

        l2_bytes = device.l2_cache_size or 0
        weight_bytes = shape_n * shape_k * (layer.b_dtype.num_bits / 8.0)
        can_flip_evict = (
            cluster_size == 1
            and m_tiles <= 2
            and (not l2_bytes or weight_bytes > 0.15 * l2_bytes or config["evict_weights_first"])
        )
        if can_flip_evict:
            evicted = valid(config | {"evict_weights_first": not config["evict_weights_first"]})
            if evicted is not None:
                yield evicted

        for raster in self._iter_refine_rasters(
            problem,
            config,
            m_groups=m_groups,
            n_groups=n_groups,
            multi_cast_a=mc_a,
            multi_cast_b=mc_b,
        ):
            raster_cfg = valid(config | {"raster_group_m": raster})
            if raster_cfg is not None:
                yield raster_cfg


class BatchInvariantTmaMmaStrategy(TmaMmaStrategy):
    """Shared batch-invariant Dense MMA strategy base for Hopper (SM90) and Blackwell (SM10x)."""

    def is_applicable(self, problem: TuningProblem) -> bool:
        return (
            self._is_dense_device_match(problem, batch_invariant=True)
            and self._has_supported_dtypes_and_scales(problem)
            and self._has_supported_accum(problem)
        )

    def _disallows_stream_k(self, problem: TuningProblem, config: dict) -> bool:
        return True

    def _fits_config(self, problem: TuningProblem, config: dict) -> bool:
        block, warp = config["block_shape"], config["warp_shape"]
        if config.get("use_stream_k", False) or warp[2] != block[2]:
            return False
        if not self._is_bi_partial_accum_depth_valid(problem, block[2]):
            return False
        return super()._fits_config(problem, config)

    def propose(self, problem: TuningProblem) -> Iterator[dict]:
        if not self.is_applicable(problem):
            return
        yield from self._propose_scheme_c(problem, batch_invariant=True)
