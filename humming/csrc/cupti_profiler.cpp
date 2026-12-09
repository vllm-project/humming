#define Py_LIMITED_API 0x030A0000
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
#define CUPTIAPI __stdcall
#else
#include <dlfcn.h>
#define CUPTIAPI
#endif

namespace {

// Stable CUPTI C ABI constants & record offsets (identical across CUDA 11/12/13).
using CUptiResult = int32_t;
using CUpti_ActivityKind = uint32_t;
using CUpti_ExternalCorrelationKind = uint32_t;
using CUpti_SubscriberHandle = void *;
using CUcontext = void *;

constexpr CUptiResult kCuptiSuccess = 0;
constexpr CUptiResult kCuptiErrorMultipleSubscribers = 39;

constexpr CUpti_ActivityKind kActivityKindKernel = 3;
constexpr CUpti_ActivityKind kActivityKindDriver = 4;
constexpr CUpti_ActivityKind kActivityKindRuntime = 5;
constexpr CUpti_ActivityKind kActivityKindConcurrentKernel = 10;
constexpr CUpti_ActivityKind kActivityKindExternalCorrelation = 39;

constexpr CUpti_ExternalCorrelationKind kExternalCorrCustom0 = 3;
constexpr uint32_t kFlushForced = 1;

// Verified byte offsets across CUpti_ActivityKernel7/8/9/10 and ExternalCorrelation.
constexpr size_t kKernelStartOffset = 16;
constexpr size_t kKernelEndOffset = 24;
constexpr size_t kKernelCorrelationIdOffset = 92;
constexpr size_t kExtCorrKindOffset = 4;
constexpr size_t kExtCorrExternalIdOffset = 8;
constexpr size_t kExtCorrCorrelationIdOffset = 16;

struct CuptiActivityHeader {
  CUpti_ActivityKind kind;
};

using CuptiCallbackFunc = void(CUPTIAPI *)(void *, uint32_t, uint32_t, const void *);
using CuptiBufferRequestFunc = void(CUPTIAPI *)(uint8_t **, size_t *, size_t *);
using CuptiBufferCompleteFunc = void(CUPTIAPI *)(CUcontext, uint32_t, uint8_t *, size_t, size_t);

using FnSubscribe = CUptiResult(CUPTIAPI *)(CUpti_SubscriberHandle *, CuptiCallbackFunc, void *);
using FnUnsubscribe = CUptiResult(CUPTIAPI *)(CUpti_SubscriberHandle);
using FnRegisterCallbacks = CUptiResult(CUPTIAPI *)(CuptiBufferRequestFunc, CuptiBufferCompleteFunc);
using FnActivityEnable = CUptiResult(CUPTIAPI *)(CUpti_ActivityKind);
using FnActivityDisable = CUptiResult(CUPTIAPI *)(CUpti_ActivityKind);
using FnActivityFlushAll = CUptiResult(CUPTIAPI *)(uint32_t);
using FnActivityGetNextRecord = CUptiResult(CUPTIAPI *)(uint8_t *, size_t, CuptiActivityHeader **);
using FnPushExternalCorrelationId = CUptiResult(CUPTIAPI *)(CUpti_ExternalCorrelationKind, uint64_t);
using FnPopExternalCorrelationId = CUptiResult(CUPTIAPI *)(CUpti_ExternalCorrelationKind, uint64_t *);
using FnGetResultString = CUptiResult(CUPTIAPI *)(CUptiResult, const char **);

struct CuptiApi {
  void *handle = nullptr;
  FnSubscribe subscribe = nullptr;
  FnUnsubscribe unsubscribe = nullptr;
  FnRegisterCallbacks register_callbacks = nullptr;
  FnActivityEnable activity_enable = nullptr;
  FnActivityDisable activity_disable = nullptr;
  FnActivityFlushAll activity_flush_all = nullptr;
  FnActivityGetNextRecord activity_get_next_record = nullptr;
  FnPushExternalCorrelationId push_external_id = nullptr;
  FnPopExternalCorrelationId pop_external_id = nullptr;
  FnGetResultString get_result_string = nullptr;
};

struct KernelSpan {
  uint32_t correlation_id;
  uint64_t start_ns;
  uint64_t end_ns;
};

CuptiApi g_api;
CUpti_SubscriberHandle g_subscriber = nullptr;
bool g_active = false;

std::mutex g_session_mutex;
std::mutex g_mutex;
std::unordered_map<uint32_t, uint64_t> g_corr_to_tag;
std::vector<KernelSpan> g_kernel_spans;

constexpr size_t kCuptiBufferSize = 2 * 1024 * 1024;
constexpr size_t kCuptiBufferAlign = 8;

template <typename T>
T read_unaligned(const void *base, size_t offset) {
  T value{};
  std::memcpy(&value, static_cast<const uint8_t *>(base) + offset, sizeof(T));
  return value;
}

std::string format_cupti_error(const char *op, CUptiResult rc) {
  const char *err_str = "unknown CUPTI error";
  if (g_api.get_result_string != nullptr) {
    g_api.get_result_string(rc, &err_str);
  }
  return std::string(op) + " failed: " + (err_str ? err_str : "unknown") + " (code " +
         std::to_string(static_cast<int>(rc)) + ")";
}

void *open_dynamic_library(const char *path, std::string &error) {
#ifdef _WIN32
  HMODULE handle = LoadLibraryA(path);
  if (handle == nullptr) {
    error = std::string("failed to load CUPTI DLL from ") + path + " (win32 error " +
            std::to_string(static_cast<unsigned long>(GetLastError())) + ")";
    return nullptr;
  }
  return reinterpret_cast<void *>(handle);
#else
  void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char *dl_err = dlerror();
    error = std::string("failed to load libcupti from ") + path + ": " +
            (dl_err ? dl_err : "unknown");
    return nullptr;
  }
  return handle;
#endif
}

void close_dynamic_library(void *handle) {
  if (handle == nullptr) {
    return;
  }
#ifdef _WIN32
  FreeLibrary(reinterpret_cast<HMODULE>(handle));
#else
  dlclose(handle);
#endif
}

template <typename Fn>
bool load_symbol(void *handle, const char *name, Fn &out, std::string &error) {
#ifdef _WIN32
  FARPROC sym = GetProcAddress(reinterpret_cast<HMODULE>(handle), name);
  if (sym == nullptr) {
    error = std::string("failed to resolve CUPTI symbol ") + name;
    return false;
  }
  out = reinterpret_cast<Fn>(sym);
  return true;
#else
  void *sym = dlsym(handle, name);
  if (sym == nullptr) {
    const char *dl_err = dlerror();
    error = std::string("failed to resolve CUPTI symbol ") + name + ": " +
            (dl_err ? dl_err : "unknown");
    return false;
  }
  out = reinterpret_cast<Fn>(sym);
  return true;
#endif
}

bool ensure_cupti_loaded(const char *lib_path, std::string &error) {
  if (g_api.handle != nullptr) {
    return true;
  }
  void *handle = open_dynamic_library(lib_path, error);
  if (handle == nullptr) {
    return false;
  }

  CuptiApi loaded;
  loaded.handle = handle;
  bool ok = load_symbol(handle, "cuptiSubscribe", loaded.subscribe, error) &&
            load_symbol(handle, "cuptiUnsubscribe", loaded.unsubscribe, error) &&
            load_symbol(handle, "cuptiActivityRegisterCallbacks", loaded.register_callbacks, error) &&
            load_symbol(handle, "cuptiActivityEnable", loaded.activity_enable, error) &&
            load_symbol(handle, "cuptiActivityDisable", loaded.activity_disable, error) &&
            load_symbol(handle, "cuptiActivityFlushAll", loaded.activity_flush_all, error) &&
            load_symbol(handle, "cuptiActivityGetNextRecord", loaded.activity_get_next_record, error) &&
            load_symbol(handle, "cuptiActivityPushExternalCorrelationId", loaded.push_external_id, error) &&
            load_symbol(handle, "cuptiActivityPopExternalCorrelationId", loaded.pop_external_id, error) &&
            load_symbol(handle, "cuptiGetResultString", loaded.get_result_string, error);
  if (!ok) {
    close_dynamic_library(handle);
    return false;
  }
  g_api = loaded;
  return true;
}

void CUPTIAPI buffer_requested(uint8_t **buffer, size_t *size, size_t *max_num_records) {
  void *ptr = nullptr;
#ifdef _WIN32
  ptr = _aligned_malloc(kCuptiBufferSize, kCuptiBufferAlign);
  if (ptr == nullptr) {
#else
  if (posix_memalign(&ptr, kCuptiBufferAlign, kCuptiBufferSize) != 0) {
#endif
    *buffer = nullptr;
    *size = 0;
    *max_num_records = 0;
    return;
  }
  *buffer = static_cast<uint8_t *>(ptr);
  *size = kCuptiBufferSize;
  *max_num_records = 0;
}

void CUPTIAPI buffer_completed(
    CUcontext /*ctx*/,
    uint32_t /*stream_id*/,
    uint8_t *buffer,
    size_t /*size*/,
    size_t valid_size) {
  if (buffer == nullptr) {
    return;
  }
  if (valid_size > 0 && g_api.activity_get_next_record != nullptr) {
    try {
      std::vector<std::pair<uint32_t, uint64_t>> local_corr;
      std::vector<KernelSpan> local_kernels;
      CuptiActivityHeader *record = nullptr;
      while (g_api.activity_get_next_record(buffer, valid_size, &record) == kCuptiSuccess) {
        if (record->kind == kActivityKindExternalCorrelation) {
          auto ext_kind = read_unaligned<uint32_t>(record, kExtCorrKindOffset);
          if (ext_kind == kExternalCorrCustom0) {
            auto ext_id = read_unaligned<uint64_t>(record, kExtCorrExternalIdOffset);
            auto corr_id = read_unaligned<uint32_t>(record, kExtCorrCorrelationIdOffset);
            local_corr.emplace_back(corr_id, ext_id);
          }
        } else if (record->kind == kActivityKindConcurrentKernel || record->kind == kActivityKindKernel) {
          auto start_ns = read_unaligned<uint64_t>(record, kKernelStartOffset);
          auto end_ns = read_unaligned<uint64_t>(record, kKernelEndOffset);
          auto corr_id = read_unaligned<uint32_t>(record, kKernelCorrelationIdOffset);
          if (end_ns > start_ns) {
            local_kernels.push_back(KernelSpan{corr_id, start_ns, end_ns});
          }
        }
      }
      if (!local_corr.empty() || !local_kernels.empty()) {
        std::lock_guard<std::mutex> lock(g_mutex);
        for (const auto &item : local_corr) {
          g_corr_to_tag[item.first] = item.second;
        }
        g_kernel_spans.insert(g_kernel_spans.end(), local_kernels.begin(), local_kernels.end());
      }
    } catch (...) {
    }
  }
#ifdef _WIN32
  _aligned_free(buffer);
#else
  std::free(buffer);
#endif
}

void cleanup_session_locked() {
  if (g_api.handle == nullptr) {
    g_active = false;
    return;
  }
  if (g_active) {
    g_api.activity_disable(kActivityKindExternalCorrelation);
    g_api.activity_disable(kActivityKindRuntime);
    g_api.activity_disable(kActivityKindDriver);
    g_api.activity_disable(kActivityKindConcurrentKernel);
    g_api.activity_flush_all(kFlushForced);
    g_active = false;
  }
  if (g_subscriber != nullptr) {
    g_api.unsubscribe(g_subscriber);
    g_subscriber = nullptr;
  }
  std::lock_guard<std::mutex> lock(g_mutex);
  g_corr_to_tag.clear();
  g_kernel_spans.clear();
}

PyObject *py_start(PyObject * /*self*/, PyObject *args) {
  const char *lib_path = nullptr;
  if (!PyArg_ParseTuple(args, "s", &lib_path)) {
    return nullptr;
  }
  std::lock_guard<std::mutex> session_lock(g_session_mutex);
  if (g_active) {
    PyErr_SetString(PyExc_RuntimeError, "CUPTI profiler session is already active");
    return nullptr;
  }

  std::string error;
  if (!ensure_cupti_loaded(lib_path, error)) {
    PyErr_SetString(PyExc_RuntimeError, error.c_str());
    return nullptr;
  }

  CUptiResult rc = g_api.subscribe(&g_subscriber, nullptr, nullptr);
  if (rc == kCuptiErrorMultipleSubscribers) {
    PyErr_SetString(
        PyExc_RuntimeError,
        "autotuning must run outside an active CUDA/torch profiler (CUPTI subscriber already active)");
    return nullptr;
  }
  if (rc != kCuptiSuccess) {
    PyErr_SetString(PyExc_RuntimeError, format_cupti_error("cuptiSubscribe", rc).c_str());
    return nullptr;
  }

  rc = g_api.register_callbacks(buffer_requested, buffer_completed);
  if (rc != kCuptiSuccess) {
    g_api.unsubscribe(g_subscriber);
    g_subscriber = nullptr;
    PyErr_SetString(
        PyExc_RuntimeError, format_cupti_error("cuptiActivityRegisterCallbacks", rc).c_str());
    return nullptr;
  }

  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_corr_to_tag.clear();
    g_kernel_spans.clear();
  }

  const CUpti_ActivityKind kinds[] = {
      kActivityKindConcurrentKernel,
      kActivityKindDriver,
      kActivityKindRuntime,
      kActivityKindExternalCorrelation,
  };
  size_t enabled_count = 0;
  for (CUpti_ActivityKind kind : kinds) {
    rc = g_api.activity_enable(kind);
    if (rc != kCuptiSuccess) {
      for (size_t i = 0; i < enabled_count; ++i) {
        g_api.activity_disable(kinds[i]);
      }
      g_api.unsubscribe(g_subscriber);
      g_subscriber = nullptr;
      PyErr_SetString(PyExc_RuntimeError, format_cupti_error("cuptiActivityEnable", rc).c_str());
      return nullptr;
    }
    ++enabled_count;
  }

  g_active = true;
  Py_RETURN_NONE;
}

PyObject *py_stop(PyObject * /*self*/, PyObject * /*args*/) {
  Py_BEGIN_ALLOW_THREADS
  {
    std::lock_guard<std::mutex> session_lock(g_session_mutex);
    cleanup_session_locked();
  }
  Py_END_ALLOW_THREADS
  Py_RETURN_NONE;
}

PyObject *py_push_tag(PyObject * /*self*/, PyObject *args) {
  unsigned long long tag_id = 0;
  if (!PyArg_ParseTuple(args, "K", &tag_id)) {
    return nullptr;
  }
  if (!g_active) {
    PyErr_SetString(PyExc_RuntimeError, "CUPTI profiler session is not active");
    return nullptr;
  }
  CUptiResult rc = g_api.push_external_id(kExternalCorrCustom0, static_cast<uint64_t>(tag_id));
  if (rc != kCuptiSuccess) {
    PyErr_SetString(
        PyExc_RuntimeError,
        format_cupti_error("cuptiActivityPushExternalCorrelationId", rc).c_str());
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject *py_pop_tag(PyObject * /*self*/, PyObject * /*args*/) {
  if (!g_active) {
    PyErr_SetString(PyExc_RuntimeError, "CUPTI profiler session is not active");
    return nullptr;
  }
  uint64_t popped = 0;
  CUptiResult rc = g_api.pop_external_id(kExternalCorrCustom0, &popped);
  if (rc != kCuptiSuccess) {
    PyErr_SetString(
        PyExc_RuntimeError,
        format_cupti_error("cuptiActivityPopExternalCorrelationId", rc).c_str());
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject *py_flush(PyObject * /*self*/, PyObject * /*args*/) {
  CUptiResult rc = kCuptiSuccess;
  bool was_active = false;
  Py_BEGIN_ALLOW_THREADS
  {
    std::lock_guard<std::mutex> session_lock(g_session_mutex);
    was_active = g_active;
    if (was_active) {
      rc = g_api.activity_flush_all(kFlushForced);
    }
  }
  Py_END_ALLOW_THREADS
  if (!was_active) {
    PyErr_SetString(PyExc_RuntimeError, "CUPTI profiler session is not active");
    return nullptr;
  }
  if (rc != kCuptiSuccess) {
    PyErr_SetString(PyExc_RuntimeError, format_cupti_error("cuptiActivityFlushAll", rc).c_str());
    return nullptr;
  }

  std::unordered_map<uint32_t, uint64_t> corr_to_tag;
  std::vector<KernelSpan> kernel_spans;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    corr_to_tag.swap(g_corr_to_tag);
    kernel_spans.swap(g_kernel_spans);
  }

  struct TagWindow {
    uint64_t min_start = std::numeric_limits<uint64_t>::max();
    uint64_t max_end = 0;
  };
  std::unordered_map<uint64_t, TagWindow> windows;
  for (const auto &span : kernel_spans) {
    auto it = corr_to_tag.find(span.correlation_id);
    if (it == corr_to_tag.end()) {
      continue;
    }
    auto &win = windows[it->second];
    if (span.start_ns < win.min_start) {
      win.min_start = span.start_ns;
    }
    if (span.end_ns > win.max_end) {
      win.max_end = span.end_ns;
    }
  }

  PyObject *result = PyDict_New();
  if (result == nullptr) {
    return nullptr;
  }
  for (const auto &entry : windows) {
    if (entry.second.max_end <= entry.second.min_start) {
      continue;
    }
    double duration_ms = static_cast<double>(entry.second.max_end - entry.second.min_start) * 1e-6;
    PyObject *key = PyLong_FromUnsignedLongLong(entry.first);
    PyObject *val = PyFloat_FromDouble(duration_ms);
    if (key == nullptr || val == nullptr || PyDict_SetItem(result, key, val) != 0) {
      Py_XDECREF(key);
      Py_XDECREF(val);
      Py_DECREF(result);
      return nullptr;
    }
    Py_DECREF(key);
    Py_DECREF(val);
  }
  return result;
}

PyMethodDef kMethods[] = {
    {"start", py_start, METH_VARARGS, "Start synchronous CUPTI kernel activity collection."},
    {"stop", py_stop, METH_NOARGS, "Stop CUPTI activity collection and release subscriber."},
    {"push_tag", py_push_tag, METH_VARARGS, "Push a uint64 external correlation tag on the current thread."},
    {"pop_tag", py_pop_tag, METH_NOARGS, "Pop the top external correlation tag on the current thread."},
    {"flush", py_flush, METH_NOARGS, "Flush CUPTI buffers and return {tag_id: duration_ms}."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModule = {
    PyModuleDef_HEAD_INIT,
    "_cupti_profiler",
    "Lightweight synchronous C++ CUPTI kernel timing profiler.",
    -1,
    kMethods,
};

} // namespace

PyMODINIT_FUNC PyInit__cupti_profiler(void) {
  return PyModule_Create(&kModule);
}
