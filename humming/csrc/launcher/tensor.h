#pragma once

#include "./tma.h"
#include "./torch_api.h"
#include "./utils.h"
#include <algorithm>
#include <cuda.h>

inline Tensor may_make_tensor_c(std::optional<Tensor> &c, const Tensor &a, KernelData &kernel_data, int64_t top_k) {
  if (c.has_value()) return c.value();

  int64_t shape_m = a.size(0);
  int64_t shape_n = kernel_data.problem_shape_n - kernel_data.pad_shape_n;
  if (kernel_data.gemm_type_id == 1) shape_m = shape_m * top_k;

  auto c_dtype = dtype_id_to_tensor_dtype(kernel_data.c_dtype_id);
  return torch_empty({shape_m, shape_n}, c_dtype, a.device());
}

inline std::optional<Tensor> make_tensor_map_buffer(const Tensor &a, KernelData &kernel_data, uint32_t num_ctas) {
  uint32_t rows = kernel_data.output_chunk_rows ? std::min(kernel_data.output_chunk_rows, kernel_data.block_shape_m) : kernel_data.block_shape_m;
  bool needs_tile_boundary = kernel_data.block_shape_m % rows != 0;
  if (kernel_data.use_tma_c && (kernel_data.gemm_type_id == 2 || kernel_data.gemm_type_id == 3 || needs_tile_boundary)) {
    return torch_empty({static_cast<int64_t>(num_ctas) * 32}, ScalarType::Int, a.device());
  }
  return std::nullopt;
}

struct ExpectedShape {
  int64_t dims[4] = {};
  int64_t ndim = 0;

  ExpectedShape() = default;
  ExpectedShape(std::initializer_list<int64_t> init) {
    for (int64_t d : init)
      push_back(d);
  }
  void push_back(int64_t d) {
    ASSERT_CHECK(ndim < 4, "expected shape rank exceeds 4");
    dims[ndim++] = d;
  }
  int64_t size() const { return ndim; }
  int64_t operator[](int64_t i) const { return dims[i]; }
};

inline void check_tensor_common(
    const Tensor &tensor, const char *name,
    int64_t expected_dev,
    ScalarType expected_dtype,
    std::optional<ExpectedShape> expected_shape_ = std::nullopt,
    bool require_data_alignment = true) {

  ASSERT_CHECK(tensor.is_contiguous(), "error: ", name, ".is_contiguous() != true");
  ASSERT_CHECK(tensor.is_cuda(), "error: ", name, ".is_cuda() != true");
  ASSERT_CHECK(tensor.get_device() == expected_dev, "error: ", name, ".get_device() != a.get_device()");
  if (require_data_alignment) check_tensor_data_alignment(tensor, name);

  if (expected_shape_.has_value()) {
    auto &expected_shape = expected_shape_.value();
    if (expected_shape.size() == 1 && expected_shape[0] == 1) {
      ASSERT_CHECK(tensor.dim() == 0 || tensor.dim() == 1, name, ".dim() != expected_shape.size() => ",
          tensor.dim(), " not in [0, 1]");
      if (tensor.dim() == 1) {
        ASSERT_CHECK(tensor.size(0) == 1, name, ".size(0) != expected_shape[0] => ",
            tensor.size(0), " != 1");
      }
    } else {
      ASSERT_CHECK(tensor.dim() == expected_shape.size(), name, ".dim() != expected_shape.size() => ",
          tensor.dim(), " != ", expected_shape.size());

      for (int64_t i = 0; i < tensor.dim(); i++) {
        ASSERT_CHECK(tensor.size(i) == expected_shape[i], name, ".size(", i, ") != expected_shape[", i, "] => ",
            tensor.size(i), " != ", expected_shape[i]);
      }
    }
  }

  ASSERT_CHECK(
      tensor.scalar_type() == expected_dtype, name, ".dtype != expected_dtype => ",
      DTYPE_TO_STRING(tensor.scalar_type()), " != ", DTYPE_TO_STRING(expected_dtype));
}

inline void check_tensor_a(const Tensor &tensor, KernelData &kernel_data, int64_t dev) {
  ExpectedShape expected_shape = {tensor.size(0)};

  int64_t shape_k = kernel_data.problem_shape_k - kernel_data.pad_shape_k;
  if (get_dtype_num_bits(kernel_data.a_dtype_id) == 4) {
    expected_shape.push_back(shape_k / 2);
  } else {
    expected_shape.push_back(shape_k);
  }
  auto expected_dtype = dtype_id_to_tensor_dtype(kernel_data.a_dtype_id);
  check_tensor_common(tensor, "a", dev, expected_dtype, expected_shape);
};

inline void check_tensor_b(Tensor &tensor, KernelData &kernel_data, int64_t dev) {
  uint32_t weight_shape_n = kernel_data.weight_shape_n;
  uint32_t weight_shape_k = kernel_data.weight_shape_k;
  uint32_t num_bits = get_dtype_num_bits(kernel_data.b_dtype_id);
  uint32_t pack_size_k = 256 / get_dtype_num_bits(kernel_data.a_dtype_id);
  if (kernel_data.use_packed_k_layout) pack_size_k = 64;

  ExpectedShape expected_shape = {};
  if (kernel_data.gemm_type_id != 0) expected_shape.push_back(kernel_data.num_experts);
  if (kernel_data.use_raw_weight || kernel_data.use_flat_weight) {
    expected_shape.push_back(weight_shape_n);
    expected_shape.push_back(weight_shape_k * num_bits / 32);
  } else {
    expected_shape.push_back(weight_shape_k / pack_size_k);
    expected_shape.push_back(weight_shape_n * pack_size_k * num_bits / 32);
  }
  check_tensor_common(tensor, "b", dev, ScalarType::Int, expected_shape);
};

inline void check_tensor_c(Tensor &tensor, KernelData &kernel_data, int64_t dev, int64_t shape_m, int64_t top_k) {
  ExpectedShape expected_shape = {shape_m * (kernel_data.gemm_type_id == 1 ? top_k : 1)};
  expected_shape.push_back(kernel_data.problem_shape_n - kernel_data.pad_shape_n);
  auto expected_dtype = dtype_id_to_tensor_dtype(kernel_data.c_dtype_id);
  check_tensor_common(tensor, "c", dev, expected_dtype, expected_shape);
};

inline void check_tensor_as(std::optional<Tensor> &tensor, KernelData &kernel_data, int64_t dev, int64_t shape_m, int64_t top_k) {
  if (get_dtype_num_bits(kernel_data.a_dtype_id) == 16) {
    ASSERT_CHECK(!tensor.has_value(), "as must be none when input quantization is disabled");
    return;
  }
  ASSERT_CHECK(tensor.has_value(), "as must not be none for 4b or 8b activation");

  uint32_t problem_shape_k = kernel_data.problem_shape_k - kernel_data.pad_shape_k;
  uint32_t group_size = kernel_data.input_scale_group_size;
  uint32_t num_groups = group_size == 0 ? 1 : CEIL_DIV(problem_shape_k, group_size);
  constexpr int64_t input_scale_m_alignment = 4;
  int64_t m_pad = (shape_m + input_scale_m_alignment - 1) / input_scale_m_alignment * input_scale_m_alignment;
  if (kernel_data.use_block_scaled_mma && group_size > 0) {
    ExpectedShape expected_shape;
    if (kernel_data.use_m_major_input_scale) {
      expected_shape = {(int64_t)CEIL_DIV(num_groups, 4), m_pad};
    } else {
      expected_shape = {shape_m, (int64_t)CEIL_DIV(num_groups, 4)};
    }
    check_tensor_common(tensor.value(), "as", dev, ScalarType::Int, expected_shape);
  } else if (kernel_data.is_tensor_input_scale) {
    ExpectedShape expected_shape = {1};
    check_tensor_common(tensor.value(), "as", dev, ScalarType::Float, expected_shape);
  } else {
    ExpectedShape expected_shape;
    if (kernel_data.use_m_major_input_scale && group_size > 0) {
      expected_shape = {(int64_t)num_groups, m_pad};
    } else if (kernel_data.use_m_major_input_scale) {
      expected_shape = {1, shape_m};
    } else {
      expected_shape = {shape_m, (int64_t)num_groups};
    }
    check_tensor_common(tensor.value(), "as", dev, ScalarType::Float, expected_shape);
  }
};

inline void check_tensor_as2(std::optional<Tensor> &tensor, KernelData &kernel_data, int64_t dev, int64_t shape_m) {
  if (!kernel_data.has_input_scale_2) {
    ASSERT_CHECK(!tensor.has_value(), "as2 is not used by input_quant_mode");
    return;
  }
  ASSERT_CHECK(tensor.has_value(), "as2 must not be none for the configured input_quant_mode");
  ExpectedShape expected_shape;
  if (kernel_data.is_tensor_input_scale_2) {
    expected_shape = {1};
  } else if (kernel_data.use_m_major_input_scale) {
    expected_shape = {1, shape_m};
  } else {
    expected_shape = {shape_m, 1};
  }
  check_tensor_common(tensor.value(), "as2", dev, ScalarType::Float, expected_shape);
};

inline void check_tensor_bs(Tensor &tensor, KernelData &kernel_data, int64_t dev) {
  if (kernel_data.is_tensor_weight_scale) {
    ExpectedShape expected_shape = {kernel_data.gemm_type_id != 0 ? kernel_data.num_experts : 1};
    check_tensor_common(tensor, "bs", dev, ScalarType::Float, expected_shape);
    return;
  }
  uint32_t problem_shape_k = kernel_data.problem_shape_k;
  uint32_t problem_shape_n = kernel_data.problem_shape_n;
  uint32_t group_size = kernel_data.weight_scale_group_size;
  uint32_t group_size_n = kernel_data.weight_scale_group_size_n;

  uint32_t num_groups = group_size == 0 ? 1 : CEIL_DIV(problem_shape_k, group_size);
  uint32_t num_groups_n = group_size_n == 0 ? 1 : CEIL_DIV(problem_shape_n, group_size_n);

  ExpectedShape expected_shape = {};
  auto expected_dtype = dtype_id_to_tensor_dtype(kernel_data.bs_dtype_id);
  if (kernel_data.gemm_type_id != 0) expected_shape.push_back(kernel_data.num_experts);
  if (kernel_data.use_block_scaled_mma && group_size > 0) {
    expected_dtype = ScalarType::Int;
    uint32_t num_bits = get_dtype_num_bits(kernel_data.a_dtype_id);
    uint32_t scale_vec = 256 / num_bits / group_size;
    if (kernel_data.mma_type == MmaType::UMMA) {
      expected_shape.push_back(CEIL_DIV(num_groups, 4));
      expected_shape.push_back(CEIL_DIV(problem_shape_n, 128) * 128);
    } else {
      expected_shape.push_back(num_groups / (scale_vec == 1 ? 2 : 4));
      expected_shape.push_back(problem_shape_n / (scale_vec == 1 ? 2 : 1));
    }
  } else {
    expected_shape.push_back(num_groups);
    if (kernel_data.is_block_weight_scale) {
      expected_shape.push_back(num_groups_n);
    } else {
      expected_shape.push_back(kernel_data.problem_shape_n);
    }
  }
  check_tensor_common(tensor, "bs", dev, expected_dtype, expected_shape);
};

inline void check_tensor_bzp(std::optional<Tensor> &tensor, KernelData &kernel_data, int64_t dev) {
  if (!kernel_data.has_zero_point) return;
  ASSERT_CHECK(tensor.has_value(), "bzp must not be none if has_zero_point");

  uint32_t num_bits = get_dtype_num_bits(kernel_data.b_dtype_id) <= 4 ? 4 : 8;
  uint32_t problem_shape_k = kernel_data.problem_shape_k;
  uint32_t group_size = kernel_data.weight_scale_group_size;
  uint32_t num_groups = group_size == 0 ? 1 : CEIL_DIV(problem_shape_k, group_size);

  ExpectedShape expected_shape = {};
  if (kernel_data.gemm_type_id != 0) expected_shape.push_back(kernel_data.num_experts);
  ScalarType expected_dtype;
  if (kernel_data.is_fp_zero_point) {
    expected_shape.push_back(num_groups);
    expected_shape.push_back(kernel_data.problem_shape_n);
    expected_dtype = dtype_id_to_tensor_dtype(kernel_data.c_dtype_id);
  } else {
    uint32_t scale_vec = 1;
    if (kernel_data.use_block_scaled_mma && get_dtype_num_bits(kernel_data.a_dtype_id) == 4 && group_size > 0) {
      scale_vec = 256 / 4 / group_size;
    }
    expected_shape.push_back(num_groups / scale_vec);
    expected_shape.push_back(kernel_data.problem_shape_n * num_bits * scale_vec / 32);
    expected_dtype = ScalarType::Int;
  }
  check_tensor_common(tensor.value(), "bzp", dev, expected_dtype, expected_shape);
};

inline void check_tensor_bias(std::optional<Tensor> &tensor, KernelData &kernel_data, int64_t dev) {
  if (!kernel_data.has_bias) return;
  ASSERT_CHECK(tensor.has_value(), "bias must not be none if has_bias");
  ExpectedShape expected_shape = {};
  if (kernel_data.gemm_type_id != 0) expected_shape.push_back(kernel_data.num_experts);
  expected_shape.push_back(kernel_data.problem_shape_n);
  auto expected_dtype = dtype_id_to_tensor_dtype(kernel_data.c_dtype_id);
  check_tensor_common(tensor.value(), "bias", dev, expected_dtype, expected_shape);
};

inline void check_tensor_bs2(std::optional<Tensor> &tensor, KernelData &kernel_data, int64_t dev) {
  if (kernel_data.is_channel_weight_scale_2) {
    ASSERT_CHECK(tensor.has_value(), "bs2 must not be none if is_channel_weight_scale_2");
    ExpectedShape expected_shape = {};
    if (kernel_data.gemm_type_id != 0) expected_shape.push_back(kernel_data.num_experts);
    expected_shape.push_back(kernel_data.problem_shape_n);
    auto expected_dtype = dtype_id_to_tensor_dtype(kernel_data.c_dtype_id);
    check_tensor_common(tensor.value(), "bs2", dev, expected_dtype, expected_shape);
    return;
  } else if (kernel_data.is_tensor_weight_scale_2) {
    ASSERT_CHECK(tensor.has_value(), "bs2 must not be none if is_tensor_weight_scale_2");
    ExpectedShape expected_shape = {kernel_data.gemm_type_id != 0 ? kernel_data.num_experts : 1};
    check_tensor_common(tensor.value(), "bs2", dev, ScalarType::Float, expected_shape);
  }
};

inline void check_tensor_locks(std::optional<Tensor> &tensor, KernelData &kernel_data, int64_t dev, uint32_t num_ctas) {
  if (!kernel_data.use_stream_k) return;
  ASSERT_CHECK(tensor.has_value(), "locks must not be none if use_stream_k");
  check_tensor_common(tensor.value(), "locks", dev, ScalarType::Int);
  const uint32_t cluster_size = kernel_data.multi_cast_size_a * kernel_data.multi_cast_size_b * kernel_data.umma_cta_group_size;
  ASSERT_CHECK(cluster_size > 0, "cluster_size must be positive");
  const uint32_t divisor = kernel_data.stream_k_merge_divisor;
  ASSERT_CHECK(divisor > 0, "stream_k_merge_divisor must be positive");
  // scheduler.cuh adds a tail of at most 1/divisor of a wave (and under one wave) to the Stream-K wave.
  const uint64_t num_cta_groups = num_ctas / cluster_size;
  const uint64_t max_tail_groups = num_cta_groups > 0 ? std::min<uint64_t>(num_cta_groups / divisor, num_cta_groups - 1) : 0;
  const uint64_t max_stream_k_tiles = (num_cta_groups + max_tail_groups) * cluster_size;
  uint64_t required_locks = max_stream_k_tiles * kernel_data.num_stream_k_locks_per_tile;
  if (kernel_data.num_stream_k_partial_words > 0) {
    // See EpiloguePipeline: a directory of 10 slices per lock and two FP32 partial tiles per CTA.
    ASSERT_CHECK(required_locks <= kernel_data.num_stream_k_locks, "more Stream-K tiles than locks");
    required_locks = uint64_t(kernel_data.num_stream_k_locks) * 11 + uint64_t(num_ctas) * 2 * kernel_data.num_stream_k_partial_words;
  }
  ASSERT_CHECK(uint64_t(tensor->numel()) >= required_locks, "locks requires at least ", required_locks, " int32 elements, got ", tensor->numel());
};

inline void check_tensor_moe(
    std::optional<Tensor> &sorted_ids,
    std::optional<Tensor> &expert_ids,
    std::optional<Tensor> &num_tokens_padded,
    std::optional<Tensor> &expert_layout,
    KernelData &kernel_data,
    int64_t dev,
    int64_t shape_m) {

  if (kernel_data.gemm_type_id == 1) {
    ASSERT_CHECK(sorted_ids.has_value(), "sorted_ids must not be none for indexed gemm");
    ASSERT_CHECK(expert_ids.has_value(), "expert_ids must not be none for indexed gemm");
    ASSERT_CHECK(num_tokens_padded.has_value(), "num_tokens_padded must not be none for indexed gemm");
    check_tensor_common(sorted_ids.value(), "sorted_ids", dev, ScalarType::Int, std::nullopt, false);
    check_tensor_common(expert_ids.value(), "expert_ids", dev, ScalarType::Int, std::nullopt, false);
    check_tensor_common(num_tokens_padded.value(), "num_tokens_padded", dev, ScalarType::Int, std::nullopt, false);
  }
  if (kernel_data.gemm_type_id == 2) {
    ASSERT_CHECK(expert_layout.has_value(), "expert_layout must not be none for grouped gemm");
    ASSERT_CHECK(expert_layout.value().scalar_type() == ScalarType::Int || expert_layout.value().scalar_type() == ScalarType::Long,
        "expert_layout.dtype must be int32 or int64, got ", DTYPE_TO_STRING(expert_layout.value().scalar_type()));
    ExpectedShape expected_shape = {kernel_data.num_experts + 1};
    check_tensor_common(expert_layout.value(), "expert_token_offset", dev, expert_layout.value().scalar_type(), expected_shape, false);
  }
  if (kernel_data.gemm_type_id == 3) {
    ASSERT_CHECK(kernel_data.num_experts > 0, "grouped masked requires at least one expert");
    ASSERT_CHECK(shape_m % kernel_data.num_experts == 0, "grouped masked input rows must divide evenly by experts");
    ASSERT_CHECK(expert_layout.has_value(), "expert_layout must not be none for grouped gemm");
    ASSERT_CHECK(expert_layout.value().scalar_type() == ScalarType::Int || expert_layout.value().scalar_type() == ScalarType::Long,
        "expert_layout.dtype must be int32 or int64, got ", DTYPE_TO_STRING(expert_layout.value().scalar_type()));
    ExpectedShape expected_shape = {kernel_data.num_experts};
    check_tensor_common(expert_layout.value(), "expert_num_tokens", dev, expert_layout.value().scalar_type(), expected_shape, false);
  }
};

inline uint64_t checked_tma_div(uint64_t num, uint64_t den, const char *name) {
  ASSERT_CHECK(den > 0 && num % den == 0, "invalid TMA tensor shape for ", name);
  return num / den;
}

inline CUtensorMap make_tma_desc_a(const Tensor &tensor, KernelData &kernel_data, CUcontext context) {
  if (!kernel_data.use_tma_a) return CUtensorMap();

  uint32_t tma_block_shape_m = kernel_data.block_shape_m / kernel_data.umma_cta_group_size;
  uint32_t tma_block_shape_k = kernel_data.block_shape_k;
  uint32_t swizzle_bytes = 128;
  uint32_t a_dtype_num_bits = get_dtype_num_bits(kernel_data.a_dtype_id);

  if (kernel_data.block_shape_k * a_dtype_num_bits == 512) {
    swizzle_bytes = 64;
  } else {
    tma_block_shape_k = 1024 / a_dtype_num_bits;
  }

  uint32_t tma_block_shape_k_packed =
      a_dtype_num_bits < 8 ? tma_block_shape_k * a_dtype_num_bits / 8 : tma_block_shape_k;

  uint64_t cols = static_cast<uint64_t>(tensor.size(-1));
  uint64_t rows = tensor.dim() == 2 ? static_cast<uint64_t>(tensor.size(0)) : checked_tma_div(static_cast<uint64_t>(tensor.numel()), cols, "a");
  if (kernel_data.mma_type == MmaType::WGMMA && a_dtype_num_bits >= 8 &&
      cols * a_dtype_num_bits % 1024 == 0 && kernel_data.block_shape_k * a_dtype_num_bits > 1024) {
    // Split physical K into complete 128-byte slabs; the last stage may be OOB.
    uint32_t slab_elements = 1024 / a_dtype_num_bits;
    uint64_t dimensions[] = {slab_elements, rows, cols / slab_elements};
    uint64_t strides[] = {cols * a_dtype_num_bits / 8, 128};
    uint32_t box[] = {slab_elements, tma_block_shape_m, kernel_data.block_shape_k / slab_elements};
    return encode_tma_desc_cached(context, get_tma_dtype(tensor.scalar_type()), 3, tensor.data_ptr(), dimensions, strides, box, get_swizzle_enum(128), "a K slabs");
  }
  return make_tma_desc_contiguous(tensor, {rows, cols}, {tma_block_shape_k_packed, tma_block_shape_m}, swizzle_bytes, context, "a");
}

inline CUtensorMap make_tma_desc_as(std::optional<Tensor> &tensor_, KernelData &kernel_data, CUcontext context) {
  if (!tensor_.has_value() || !kernel_data.use_tma_as) return CUtensorMap();

  uint32_t block_shape_m = kernel_data.block_shape_m;
  if (kernel_data.gemm_type_id == 2 || kernel_data.gemm_type_id == 3) block_shape_m += 4;
  uint32_t block_shape_k = kernel_data.block_shape_k;
  uint32_t group_size = kernel_data.input_scale_group_size;
  uint32_t num_groups = group_size == 0 ? 1 : CEIL_DIV(block_shape_k, group_size);

  const Tensor &tensor = tensor_.value();
  uint64_t numel = static_cast<uint64_t>(tensor.numel());
  if (group_size == 0) {
    return make_tma_desc_contiguous(tensor, {numel}, {block_shape_m}, 0, context, "as");
  }

  uint64_t cols = static_cast<uint64_t>(tensor.size(-1));
  uint64_t rows = tensor.dim() == 2 ? static_cast<uint64_t>(tensor.size(0)) : checked_tma_div(numel, cols, "as");
  if (kernel_data.use_block_scaled_mma) {
    uint32_t stage_words = CEIL_DIV(num_groups, 4);
    // Row-major boxes hold the tile's rows only; narrow stages load a whole 16-byte vector.
    if (!kernel_data.use_m_major_input_scale)
      return make_tma_desc_contiguous(tensor, {rows, cols}, {std::max(stage_words, 4u), kernel_data.block_shape_m}, 0, context, "as");
    if (block_shape_m <= 256) return make_tma_desc_contiguous(tensor, {rows, cols}, {block_shape_m, stage_words}, 0, context, "as");

    // A box holds at most 256 elements per dimension: address the M rows as 64-bit pairs.
    uint64_t row_stride = tensor.dim() == 2 ? static_cast<uint64_t>(tensor.stride(0)) * tensor.element_size() : cols * tensor.element_size();
    if (tensor.dim() != 2) ASSERT_CHECK(tensor.is_contiguous(), "TMA tensor wide M-major AS must be contiguous");
    uint64_t dimensions[] = {checked_tma_div(cols, 2, "wide M-major AS"), rows};
    uint64_t strides[] = {row_stride};
    uint32_t box[] = {block_shape_m / 2, stage_words};
    return encode_tma_desc_cached(context, CU_TENSOR_MAP_DATA_TYPE_UINT64, 2, tensor.data_ptr(), dimensions, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE, "wide M-major AS");
  }

  return make_tma_desc_contiguous(tensor, {rows, cols}, {block_shape_m, num_groups}, 0, context, "as");
}

inline CUtensorMap make_tma_desc_as2(std::optional<Tensor> &tensor_, KernelData &kernel_data, CUcontext context) {
  if (!tensor_.has_value() || !kernel_data.use_tma_as2) return CUtensorMap();

  uint32_t block_shape_m = kernel_data.block_shape_m;
  if (kernel_data.gemm_type_id == 2 || kernel_data.gemm_type_id == 3) block_shape_m += 4;
  const Tensor &tensor = tensor_.value();
  return make_tma_desc_contiguous(tensor, {static_cast<uint64_t>(tensor.numel())}, {block_shape_m}, 0, context, "as2");
}

inline CUtensorMap make_tma_desc_b(const Tensor &tensor, KernelData &kernel_data, CUcontext context) {
  if (!kernel_data.use_tma_b) return CUtensorMap();

  uint32_t num_bits = get_dtype_num_bits(kernel_data.b_dtype_id);
  uint32_t block_shape_n = kernel_data.block_shape_n;
  uint32_t block_shape_k = kernel_data.block_shape_k;

  if (kernel_data.use_flat_weight) {
    bool use_wgmma_ss = kernel_data.mma_type == MmaType::WGMMA && !kernel_data.use_ldmatrix_dequant;
    uint64_t warp_n = use_wgmma_ss ? kernel_data.warp_shape_n : 16;
    uint64_t shape_n = kernel_data.weight_shape_n;
    uint64_t num_experts = std::max(1u, kernel_data.num_experts);
    uint64_t row_bytes = uint64_t(tensor.size(-1)) * 4;
    uint64_t dimensions[] = {64, shape_n / warp_n, warp_n / 16, row_bytes / 16, num_experts};
    uint64_t strides[] = {warp_n * 16, 256, shape_n * 16, shape_n * row_bytes};
    uint32_t box[] = {64, uint32_t(block_shape_n / warp_n), uint32_t(warp_n / 16), block_shape_k * num_bits / 128, 1};
    return encode_tma_desc_cached(context, CU_TENSOR_MAP_DATA_TYPE_INT32, 5, tensor.data_ptr(), dimensions, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE, "flat weights");
  }

  uint64_t numel = static_cast<uint64_t>(tensor.numel());
  if (kernel_data.use_raw_weight) {
    // FP4/FP6 in an f8f6f4 instruction uses padded 16-element blocks in SMEM.
    bool expand_low_bit = num_bits < 8 && get_dtype_num_bits(kernel_data.a_dtype_id) == 8;
    uint32_t smem_bits = expand_low_bit ? 8 : num_bits;
    uint32_t swizzle_bytes = expand_low_bit ? 128 : std::min(128u, block_shape_k * smem_bits / 8);
    uint32_t box_n = std::min(256u, kernel_data.use_umma_ss ? std::max(128u, block_shape_n) : block_shape_n);
    if (expand_low_bit) {
      uint64_t dimensions[] = {uint64_t(tensor.size(-1)) * 32 / num_bits, uint64_t(kernel_data.weight_shape_n), std::max(1u, kernel_data.num_experts)};
      uint64_t strides[] = {uint64_t(tensor.size(-1)) * 4, uint64_t(tensor.size(-1)) * 4 * kernel_data.weight_shape_n};
      uint32_t box[] = {swizzle_bytes, box_n, 1};
      return encode_tma_desc_cached(
          context,
          num_bits == 4 ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B : CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B,
          kernel_data.num_experts > 1 ? 3 : 2,
          tensor.data_ptr(),
          dimensions,
          strides,
          box,
          get_swizzle_enum(swizzle_bytes),
          "expanded low-bit weights");
    }
    uint64_t last_dim = static_cast<uint64_t>(tensor.size(-1));
    if (kernel_data.num_experts <= 1) {
      return make_tma_desc_contiguous(tensor, {checked_tma_div(numel, last_dim, "b"), last_dim}, {swizzle_bytes / 4, box_n}, swizzle_bytes, context, "b");
    }
    uint64_t shape_n = static_cast<uint64_t>(kernel_data.weight_shape_n);
    return make_tma_desc_contiguous(tensor, {checked_tma_div(numel, shape_n * last_dim, "b"), shape_n, last_dim}, {swizzle_bytes / 4, box_n, 1}, swizzle_bytes, context, "b");
  }

  uint32_t pack_size_k = 256 / get_dtype_num_bits(kernel_data.a_dtype_id);
  if (kernel_data.use_packed_k_layout) pack_size_k = 64;

  uint64_t k_packs = kernel_data.weight_shape_k / pack_size_k;
  uint64_t n_words = uint64_t(kernel_data.weight_shape_n) * num_bits / 32;
  if (kernel_data.num_experts <= 1) {
    return make_tma_desc_contiguous(tensor, {k_packs, n_words, pack_size_k}, {pack_size_k, block_shape_n * num_bits / 32, block_shape_k / pack_size_k}, 0, context, "b");
  }
  uint64_t experts = checked_tma_div(numel, k_packs * n_words * pack_size_k, "b");
  return make_tma_desc_contiguous(tensor, {experts, k_packs, n_words, pack_size_k}, {pack_size_k, block_shape_n * num_bits / 32, block_shape_k / pack_size_k, 1}, 0, context, "b");
}

inline CUtensorMap make_tma_desc_c(const Tensor &tensor, KernelData &kernel_data, CUcontext context) {
  if (!kernel_data.use_tma_c) return CUtensorMap();
  uint64_t cols = static_cast<uint64_t>(tensor.size(-1));
  uint64_t rows = tensor.dim() == 2 ? static_cast<uint64_t>(tensor.size(0)) : checked_tma_div(static_cast<uint64_t>(tensor.numel()), cols, "c");
  const uint32_t tile_rows = kernel_data.output_tile_rows;
  if (cols % 64 != 0) return make_tma_desc_contiguous(tensor, {rows, cols}, {64, tile_rows}, 128, context, "c");

  ASSERT_CHECK(tensor.is_contiguous(), "TMA tensor c must be contiguous");
  const uint32_t columns = kernel_data.output_tile_columns;
  uint64_t dimensions[] = {64, rows, cols / 64};
  uint64_t strides[] = {cols * 2, 128};
  uint32_t box[] = {64, tile_rows, columns / 64};
  return encode_tma_desc_cached(context, get_tma_dtype(tensor.scalar_type()), 3, tensor.data_ptr(), dimensions, strides, box, get_swizzle_enum(128), "c N slabs");
}

inline CUtensorMap make_tma_desc_bs(const Tensor &tensor, KernelData &kernel_data, CUcontext context) {
  if (!kernel_data.use_tma_bs) return CUtensorMap();

  uint32_t block_shape_n = kernel_data.block_shape_n;
  uint32_t block_shape_k = kernel_data.block_shape_k;
  uint32_t group_size = kernel_data.weight_scale_group_size;
  uint32_t num_groups = group_size == 0 ? 1 : CEIL_DIV(block_shape_k, group_size);

  uint64_t num_experts = std::max(1u, kernel_data.num_experts);
  uint64_t last_dim = static_cast<uint64_t>(tensor.size(-1));
  uint64_t mid_dim = checked_tma_div(static_cast<uint64_t>(tensor.numel()), num_experts * last_dim, "bs");

  if (kernel_data.use_block_scaled_mma && kernel_data.is_group_weight_scale) {
    uint32_t num_bits = get_dtype_num_bits(kernel_data.a_dtype_id);
    uint32_t scale_vec = 256 / num_bits / group_size;
    uint32_t packed_block_n = block_shape_n / (scale_vec == 1 ? 2 : 1);
    uint32_t packed_num_groups = num_groups / (scale_vec == 1 ? 2 : 4);
    if (kernel_data.mma_type == MmaType::UMMA) {
      packed_block_n = std::max(block_shape_n, 128u);
      packed_num_groups = CEIL_DIV(num_groups, 4);
    }
    if (packed_block_n > 256) {
      return make_tma_desc_contiguous(tensor, {num_experts, mid_dim, checked_tma_div(last_dim, 8, "bs"), 8}, {8, packed_block_n / 8, packed_num_groups, 1}, 0, context, "bs");
    }
    return make_tma_desc_contiguous(tensor, {num_experts, mid_dim, last_dim}, {packed_block_n, packed_num_groups, 1}, 0, context, "bs");
  }

  return make_tma_desc_contiguous(tensor, {num_experts, mid_dim, checked_tma_div(last_dim, 16, "bs"), 16}, {16, block_shape_n / 16, num_groups, 1}, 0, context, "bs");
}

inline CUtensorMap make_tma_desc_bzp(std::optional<Tensor> &tensor_, KernelData &kernel_data, CUcontext context) {
  if (!tensor_.has_value() || !kernel_data.use_tma_bzp) return CUtensorMap();

  uint32_t block_shape_n = kernel_data.block_shape_n;
  uint32_t block_shape_k = kernel_data.block_shape_k;
  uint32_t group_size = kernel_data.weight_scale_group_size;
  uint32_t num_groups = group_size == 0 ? 1 : CEIL_DIV(block_shape_k, group_size);

  const Tensor &tensor = tensor_.value();
  uint64_t num_experts = std::max(1u, kernel_data.num_experts);
  uint64_t last_dim = static_cast<uint64_t>(tensor.size(-1));
  uint64_t mid_dim = checked_tma_div(static_cast<uint64_t>(tensor.numel()), num_experts * last_dim, "bzp");

  if (kernel_data.is_fp_zero_point) {
    return make_tma_desc_contiguous(tensor, {num_experts, mid_dim, last_dim}, {block_shape_n, num_groups, 1}, 0, context, "bzp");
  }

  uint32_t num_bits = get_dtype_num_bits(kernel_data.b_dtype_id) <= 4 ? 4 : 8;
  if (kernel_data.use_block_scaled_mma && get_dtype_num_bits(kernel_data.a_dtype_id) == 4 && group_size > 0) {
    uint32_t scale_vec = 256 / 4 / group_size;
    if (scale_vec > 1) return make_tma_desc_contiguous(tensor, {num_experts, mid_dim, last_dim}, {block_shape_n * num_bits * scale_vec / 32, num_groups / scale_vec, 1}, 0, context, "bzp");
  }
  return make_tma_desc_contiguous(tensor, {num_experts, mid_dim, last_dim}, {block_shape_n * num_bits / 32, num_groups, 1}, 0, context, "bzp");
}

inline CUtensorMap make_tma_desc_bias(std::optional<Tensor> &tensor_, KernelData &kernel_data, CUcontext context) {
  if (!tensor_.has_value() || !kernel_data.use_tma_bias) return CUtensorMap();

  uint32_t block_shape_n = kernel_data.block_shape_n;
  const Tensor &tensor = tensor_.value();
  uint64_t num_experts = std::max(1u, kernel_data.num_experts);
  uint64_t mid_dim = checked_tma_div(static_cast<uint64_t>(tensor.numel()), num_experts * 32, "bias");
  return make_tma_desc_contiguous(tensor, {num_experts, mid_dim, 32}, {32, block_shape_n / 32, 1}, 0, context, "bias");
}

inline CUtensorMap make_tma_desc_bs2(std::optional<Tensor> &tensor_, KernelData &kernel_data, CUcontext context) {
  if (!tensor_.has_value() || !kernel_data.use_tma_bs2) return CUtensorMap();

  uint32_t block_shape_n = kernel_data.block_shape_n;
  const Tensor &tensor = tensor_.value();
  uint64_t num_experts = std::max(1u, kernel_data.num_experts);
  uint64_t mid_dim = checked_tma_div(static_cast<uint64_t>(tensor.numel()), num_experts * 32, "bs2");
  return make_tma_desc_contiguous(tensor, {num_experts, mid_dim, 32}, {32, block_shape_n / 32, 1}, 0, context, "bs2");
}
