#pragma once

#include <humming/utils/base.cuh>

// Gathered K stage rows hold kRowBytes of 4-bit weights each. The 16-byte chunk of
// a row is XOR-swizzled so the eight rows of one ldmatrix phase hit distinct banks.
template <uint32_t kRowBytes>
CUDA_INLINE constexpr uint32_t gathered_chunk_swizzle(uint32_t row) {
  constexpr uint32_t kRowsPerLine = kRowBytes >= 128 ? 1 : 128 / kRowBytes;
  constexpr uint32_t kChunks = kRowBytes / 16;
  return row / kRowsPerLine % (kChunks < 8 ? kChunks : 8);
}

template <typename T>
CUDA_INLINE T ld_shared_val(uint32_t smem) {
  T val;
  if constexpr (sizeof(T) == 16) {
    uint4 v;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(smem));
    val = *reinterpret_cast<const T *>(&v);
  } else if constexpr (sizeof(T) == 8) {
    uint2 v;
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(smem));
    val = *reinterpret_cast<const T *>(&v);
  } else if constexpr (sizeof(T) == 4) {
    uint32_t v;
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(smem));
    val = *reinterpret_cast<const T *>(&v);
  } else if constexpr (sizeof(T) == 2) {
    uint16_t v;
    asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(smem));
    val = *reinterpret_cast<const T *>(&v);
  } else if constexpr (sizeof(T) == 1) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(smem));
    uint8_t b = static_cast<uint8_t>(v);
    val = *reinterpret_cast<const T *>(&b);
  } else {
    static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8 || sizeof(T) == 16);
  }
  return val;
}

template <typename T>
CUDA_INLINE void st_shared_val(uint32_t smem, const T &val) {
  if constexpr (sizeof(T) == 16) {
    const uint4 v = *reinterpret_cast<const uint4 *>(&val);
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "r"(smem), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
  } else if constexpr (sizeof(T) == 8) {
    const uint2 v = *reinterpret_cast<const uint2 *>(&val);
    asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" : : "r"(smem), "r"(v.x), "r"(v.y) : "memory");
  } else if constexpr (sizeof(T) == 4) {
    const uint32_t v = *reinterpret_cast<const uint32_t *>(&val);
    asm volatile("st.shared.b32 [%0], %1;\n" : : "r"(smem), "r"(v) : "memory");
  } else if constexpr (sizeof(T) == 2) {
    const uint16_t v = *reinterpret_cast<const uint16_t *>(&val);
    asm volatile("st.shared.u16 [%0], %1;\n" : : "r"(smem), "h"(v) : "memory");
  } else if constexpr (sizeof(T) == 1) {
    const uint32_t v = static_cast<uint32_t>(*reinterpret_cast<const uint8_t *>(&val));
    asm volatile("st.shared.u8 [%0], %1;\n" : : "r"(smem), "r"(v) : "memory");
  } else {
    static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8 || sizeof(T) == 16);
  }
}

template <int count, bool kTranspose = false>
CUDA_INLINE void ld_shared(uint32_t smem, int4 *regs_ptr) {
  uint32_t *a = reinterpret_cast<uint32_t *>(regs_ptr);
  if constexpr (kTranspose) {
    static_assert(count == 4, "transposed loads support count 4");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(smem));
  } else if constexpr (count == 4) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(smem));
  } else if constexpr (count == 2) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(a[0]), "=r"(a[1])
                 : "r"(smem));
  } else if constexpr (count == 1) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
                 : "=r"(a[0])
                 : "r"(smem));
  } else {
    static_assert(count == 1 || count == 2 || count == 4, "invalid count");
  }
}

template <int count>
CUDA_INLINE void ld_shared(const int4 *smem_ptr, int4 *regs_ptr) {
  ld_shared<count>(cast_smem_ptr_to_uint(smem_ptr), regs_ptr);
}

template <int kSourceBits, int count, bool kUseNative = false>
CUDA_INLINE void ld_shared_dequant(uint32_t smem, uint32_t *a) {
  static_assert(kSourceBits == 2 || kSourceBits == 4);
  static_assert(count == 2 || count == 4);
  if constexpr (kUseNative && kSourceBits == 4) {
    if constexpr (count == 4) {
      asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.s8.s4 {%0,%1,%2,%3}, [%4];"
          : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem));
    } else {
      asm volatile("ldmatrix.sync.aligned.m8n16.x2.shared.s8.s4 {%0,%1}, [%2];"
          : "=r"(a[0]), "=r"(a[1]) : "r"(smem));
    }
    return;
  }
  // Transposed loads are reserved for integer-expansion placeholders in this kernel.
  if constexpr (count == 4) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem));
  } else {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
        : "=r"(a[0]), "=r"(a[1]) : "r"(smem));
  }
}

template <int count, bool kTranspose = false>
CUDA_INLINE void st_shared(uint32_t smem, const uint32_t *a) {
  if constexpr (count == 4) {
    if constexpr (kTranspose) {
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(smem), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]) : "memory");
    } else {
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(smem), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]) : "memory");
    }
  } else if constexpr (count == 2) {
    if constexpr (kTranspose) {
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 [%0], {%1, %2};"
                   :: "r"(smem), "r"(a[0]), "r"(a[1]) : "memory");
    } else {
      asm volatile("stmatrix.sync.aligned.m8n8.x2.shared.b16 [%0], {%1, %2};"
                   :: "r"(smem), "r"(a[0]), "r"(a[1]) : "memory");
    }
  } else if constexpr (count == 1) {
    if constexpr (kTranspose) {
      asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared::cta.b16 [%0], {%1};"
                   :: "r"(smem), "r"(a[0]) : "memory");
    } else {
      asm volatile("stmatrix.sync.aligned.m8n8.x1.shared.b16 [%0], {%1};"
                   :: "r"(smem), "r"(a[0]) : "memory");
    }
  } else {
    static_assert(count == 1 || count == 2 || count == 4, "invalid count");
  }
}


template <int count>
CUDA_INLINE void st_shared(const int4 *smem_ptr, int4 *regs_ptr) {
  const uint32_t *values = reinterpret_cast<const uint32_t *>(regs_ptr);
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  st_shared<count>(smem, values);
}


template <int count, typename SmemAddr>
CUDA_INLINE void aiu_ld_shared(
    SmemAddr smem_ptr, uint32_t *regs_ptr,
    uint32_t smem_dim,
    uint32_t smem_offset1, uint32_t smem_offset2) {
  uint32_t *a = reinterpret_cast<uint32_t *>(regs_ptr);
  uint32_t smem = cast_smem_ptr_to_uint(smem_ptr);
  if constexpr (count == 4) {
    asm volatile("ppu.ldmatrix.sync.aligned.m8n8.x4.swzl.shared.b16 {%0, %1, %2, %3}, [%4], "
                 "{0, %5, 1, %6, 1, %7};\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(smem), "r"(smem_offset1), "r"(smem_dim), "r"(smem_offset2));
  } else if constexpr (count == 2) {
    asm volatile("ppu.ldmatrix.sync.aligned.m8n8.x2.swzl.shared.b16 {%0, %1}, [%2], "
                 "{0, %3, 1, %4, 1, %5};\n"
                 : "=r"(a[0]), "=r"(a[1])
                 : "r"(smem), "r"(smem_offset1), "r"(smem_dim), "r"(smem_offset2));
  } else {
    static_assert(count == 2 || count == 4, "invalid count");
  }
}
