#pragma once

#include "./torch_api.h"
#include <array>
#include <cstring>
#include <cuda.h>
#include <initializer_list>
#include <vector>

#if CUDA_VERSION < 12080
// CUDA 12.8 added these Driver API values. Wheels built with older headers can
// still use them when running with a Blackwell-capable driver.
inline constexpr CUtensorMapDataType CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B = static_cast<CUtensorMapDataType>(14);
inline constexpr CUtensorMapDataType CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B = static_cast<CUtensorMapDataType>(15);
#endif

inline CUtensorMapDataType get_tma_dtype(ScalarType type) {
  switch (type) {
    case ScalarType::Float: return CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
    case ScalarType::Half: return CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
    case ScalarType::BFloat16: return CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    case ScalarType::Int: return CU_TENSOR_MAP_DATA_TYPE_INT32;
    case ScalarType::Long: return CU_TENSOR_MAP_DATA_TYPE_INT64;
    case ScalarType::Short: return CU_TENSOR_MAP_DATA_TYPE_UINT16;
    case ScalarType::Char: return CU_TENSOR_MAP_DATA_TYPE_UINT8;
    case ScalarType::Byte: return CU_TENSOR_MAP_DATA_TYPE_UINT8;
    case ScalarType::Float8_e8m0fnu: return CU_TENSOR_MAP_DATA_TYPE_UINT8;
    case ScalarType::Float8_e5m2: return CU_TENSOR_MAP_DATA_TYPE_UINT8;
    case ScalarType::Float8_e4m3fn: return CU_TENSOR_MAP_DATA_TYPE_UINT8;
    case ScalarType::Float8_e4m3fnuz: return CU_TENSOR_MAP_DATA_TYPE_UINT8;
    default: ASSERT_CHECK(false, "Unsupported torch dtype for TMA");
  }
}

inline CUtensorMapSwizzle get_swizzle_enum(uint32_t swizzle_bytes) {
  if (swizzle_bytes == 0) return CU_TENSOR_MAP_SWIZZLE_NONE;
  if (swizzle_bytes == 32) return CU_TENSOR_MAP_SWIZZLE_32B;
  if (swizzle_bytes == 64) return CU_TENSOR_MAP_SWIZZLE_64B;
  if (swizzle_bytes == 128) return CU_TENSOR_MAP_SWIZZLE_128B;
  ASSERT_CHECK(false, "Unsupported swizzle bytes. Must be 0, 32, 64, or 128.");
}

struct TmaDescCacheKey {
  CUcontext context = nullptr;
  const void *data_ptr = nullptr;
  uint32_t dtype = 0;
  uint32_t swizzle = 0;
  uint32_t ndim = 0;
  uint64_t dims[5] = {};
  uint64_t strides[4] = {};
  uint32_t box[5] = {};

  bool operator==(const TmaDescCacheKey &other) const {
    return context == other.context && data_ptr == other.data_ptr && dtype == other.dtype &&
           swizzle == other.swizzle && ndim == other.ndim &&
           std::memcmp(dims, other.dims, ndim * sizeof(uint64_t)) == 0 &&
           (ndim <= 1 || std::memcmp(strides, other.strides, (ndim - 1) * sizeof(uint64_t)) == 0) &&
           std::memcmp(box, other.box, ndim * sizeof(uint32_t)) == 0;
  }
};

inline size_t hash_tma_desc_key(const TmaDescCacheKey &k) {
  uint64_t h = reinterpret_cast<uintptr_t>(k.data_ptr) ^ (reinterpret_cast<uintptr_t>(k.context) * 0x9e3779b97f4a7c15ULL);
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  h ^= (static_cast<uint64_t>(k.dtype) << 8) ^ (static_cast<uint64_t>(k.swizzle) << 16) ^ k.ndim;
  for (uint32_t i = 0; i < k.ndim; ++i) {
    h = (h * 0x9e3779b97f4a7c15ULL) ^ k.dims[i] ^ (static_cast<uint64_t>(k.box[i]) << 32);
  }
  for (uint32_t i = 0; i + 1 < k.ndim; ++i) {
    h = (h * 0x9e3779b97f4a7c15ULL) ^ k.strides[i];
  }
  return static_cast<size_t>(h ^ (h >> 31));
}

inline CUtensorMap encode_tma_desc_cached(
    CUcontext context,
    CUtensorMapDataType tma_dtype,
    uint32_t ndim,
    void *data_ptr,
    const uint64_t *gmem_dims,
    const uint64_t *gmem_strides,
    const uint32_t *smem_dims,
    CUtensorMapSwizzle swizzle,
    const char *name = "tensor") {
  ASSERT_CHECK(ndim >= 1 && ndim <= 5, "TMA ndim out of range for ", name, ": ", ndim);

  TmaDescCacheKey key;
  key.context = context;
  key.data_ptr = data_ptr;
  key.dtype = static_cast<uint32_t>(tma_dtype);
  key.swizzle = static_cast<uint32_t>(swizzle);
  key.ndim = ndim;
  for (uint32_t i = 0; i < ndim; ++i) {
    key.dims[i] = gmem_dims[i];
    key.box[i] = smem_dims[i];
  }
  for (uint32_t i = 0; i + 1 < ndim; ++i) {
    key.strides[i] = gmem_strides[i];
  }

  // A model step encodes a few thousand distinct descriptors (several per GEMM, hundreds of
  // GEMMs), so the cache must hold all of them or entries are evicted before they are reused.
  constexpr size_t CACHE_SIZE = 8192;
  static_assert(sizeof(CUtensorMap) == 16 * sizeof(uint64_t));
  // Store descriptor bytes with 8-byte alignment to avoid 64-byte over-aligned
  // thread_local storage in dynamically loaded Windows DLLs.
  struct CacheEntry {
    TmaDescCacheKey key;
    std::array<uint64_t, 16> desc;
    bool valid = false;
  };
  thread_local std::vector<CacheEntry> cache(CACHE_SIZE);

  size_t slot = hash_tma_desc_key(key) & (CACHE_SIZE - 1);
  CacheEntry &entry = cache[slot];
  if (entry.valid && entry.key == key) {
    CUtensorMap tmap;
    std::memcpy(&tmap, entry.desc.data(), sizeof(CUtensorMap));
    return tmap;
  }

  static constexpr uint32_t element_strides[5] = {1, 1, 1, 1, 1};
  static constexpr uint64_t zero_stride[1] = {0};
  CUtensorMap tmap = {};
  CUresult res = cuTensorMapEncodeTiled(
      &tmap,
      tma_dtype,
      ndim,
      data_ptr,
      gmem_dims,
      ndim > 1 ? gmem_strides : zero_stride,
      smem_dims,
      element_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  if (res != CUDA_SUCCESS) {
    const char *errStr = nullptr;
    cuGetErrorString(res, &errStr);
    ASSERT_CHECK(false, "TMA Encode Failed for ", name, ": ", errStr);
  }

  entry.key = key;
  std::memcpy(entry.desc.data(), &tmap, sizeof(CUtensorMap));
  entry.valid = true;
  return tmap;
}

inline CUtensorMap make_tma_desc_contiguous(
    const Tensor &tensor,
    std::initializer_list<uint64_t> dims_outer_to_inner,
    std::initializer_list<uint32_t> smem_dims,
    uint32_t swizzle_bytes,
    CUcontext context,
    const char *name = "tensor") {
  uint32_t ndim = static_cast<uint32_t>(dims_outer_to_inner.size());
  ASSERT_CHECK(ndim >= 1 && ndim <= 5 && smem_dims.size() == ndim, "TMA ndim mismatch for ", name);
  ASSERT_CHECK(tensor.is_contiguous(), "TMA tensor ", name, " must be contiguous");

  uint64_t gmem_dims[5];
  uint64_t gmem_strides[4];
  uint32_t box[5];
  uint64_t total_numel = 1;
  uint32_t idx = ndim;
  for (uint64_t dim : dims_outer_to_inner) {
    gmem_dims[--idx] = dim;
    total_numel *= dim;
  }
  ASSERT_CHECK(total_numel == static_cast<uint64_t>(tensor.numel()), "TMA numel mismatch for ", name);
  idx = 0;
  for (uint32_t dim : smem_dims)
    box[idx++] = dim;
  uint64_t stride = static_cast<uint64_t>(tensor.element_size());
  for (uint32_t i = 0; i + 1 < ndim; ++i) {
    stride *= gmem_dims[i];
    gmem_strides[i] = stride;
  }
  return encode_tma_desc_cached(
      context,
      get_tma_dtype(tensor.scalar_type()),
      ndim,
      tensor.data_ptr(),
      gmem_dims,
      gmem_strides,
      box,
      get_swizzle_enum(swizzle_bytes),
      name);
}
