#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cupti.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

#if CUPTI_API_VERSION >= 130000
using KernelRecord = CUpti_ActivityKernel10;
#elif CUPTI_API_VERSION >= 22
using KernelRecord = CUpti_ActivityKernel9;
#elif CUPTI_API_VERSION >= 18
using KernelRecord = CUpti_ActivityKernel8;
#else
using KernelRecord = CUpti_ActivityKernel7;
#endif

using FnSubscribe = CUptiResult (*)(CUpti_SubscriberHandle *, CUpti_CallbackFunc, void *);
using FnUnsubscribe = CUptiResult (*)(CUpti_SubscriberHandle);
using FnRegisterCallbacks = CUptiResult (*)(CUpti_BuffersCallbackRequestFunc, CUpti_BuffersCallbackCompleteFunc);
using FnActivityEnable = CUptiResult (*)(CUpti_ActivityKind);
using FnActivityDisable = CUptiResult (*)(CUpti_ActivityKind);
using FnActivityFlushAll = CUptiResult (*)(uint32_t);
using FnActivityGetNextRecord = CUptiResult (*)(uint8_t *, size_t, CUpti_Activity **);
using FnPushExternalCorrelationId = CUptiResult (*)(CUpti_ExternalCorrelationKind, uint64_t);
using FnPopExternalCorrelationId = CUptiResult (*)(CUpti_ExternalCorrelationKind, uint64_t *);
using FnGetResultString = CUptiResult (*)(CUptiResult, const char **);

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
bool g_callbacks_registered = false;
bool g_active = false;

std::mutex g_mutex;
std::unordered_map<uint32_t, uint64_t> g_corr_to_tag;
std::vector<KernelSpan> g_kernel_spans;

constexpr size_t kCuptiBufferSize = 2 * 1024 * 1024;
constexpr size_t kCuptiBufferAlign = 8;

std::string format_cupti_error(const char *op, CUptiResult rc) {
  const char *err_str = "unknown CUPTI error";
  if (g_api.get_result_string != nullptr) {
    g_api.get_result_string(rc, &err_str);
  }
  return std::string(op) + " failed: " + (err_str ? err_str : "unknown") + " (code " + std::to_string(static_cast<int>(rc)) + ")";
}

template <typename Fn>
bool load_symbol(void *handle, const char *name, Fn &out, std::string &error) {
  void *sym = dlsym(handle, name);
  if (sym == nullptr) {
    error = std::string("failed to resolve CUPTI symbol ") + name + ": " + (dlerror() ? dlerror() : "unknown");
    return false;
  }
  out = reinterpret_cast<Fn>(sym);
  return true;
}

bool ensure_cupti_loaded(const char *lib_path, std::string &error) {
  if (g_api.handle != nullptr) {
    return true;
  }
  void *handle = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    error = std::string("failed to load libcupti from ") + lib_path + ": " + (dlerror() ? dlerror() : "unknown");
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
    dlclose(handle);
    return false;
  }
  g_api = loaded;
  return true;
}

void CUPTIAPI buffer_requested(uint8_t **buffer, size_t *size, size_t *max_num_records) {
  void *ptr = nullptr;
  if (posix_memalign(&ptr, kCuptiBufferAlign, kCuptiBufferSize) != 0) {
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
    std::vector<std::pair<uint32_t, uint64_t>> local_corr;
    std::vector<KernelSpan> local_kernels;
    CUpti_Activity *record = nullptr;
    while (g_api.activity_get_next_record(buffer, valid_size, &record) == CUPTI_SUCCESS) {
      if (record->kind == CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION) {
        const auto *ext = reinterpret_cast<const CUpti_ActivityExternalCorrelation *>(record);
        if (ext->externalKind == CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0) {
          local_corr.emplace_back(ext->correlationId, ext->externalId);
        }
      } else if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL ||
                 record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
        const auto *kernel = reinterpret_cast<const KernelRecord *>(record);
        if (kernel->end > kernel->start) {
          local_kernels.push_back(KernelSpan{kernel->correlationId, kernel->start, kernel->end});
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
  }
  std::free(buffer);
}

void cleanup_session_locked() {
  if (g_api.handle == nullptr) {
    g_active = false;
    return;
  }
  if (g_active) {
    g_api.activity_disable(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION);
    g_api.activity_disable(CUPTI_ACTIVITY_KIND_RUNTIME);
    g_api.activity_disable(CUPTI_ACTIVITY_KIND_DRIVER);
    g_api.activity_disable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    g_api.activity_flush_all(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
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
  if (rc == CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED) {
    PyErr_SetString(
        PyExc_RuntimeError,
        "autotuning must run outside an active CUDA/torch profiler (CUPTI subscriber already active)");
    return nullptr;
  }
  if (rc != CUPTI_SUCCESS) {
    PyErr_SetString(PyExc_RuntimeError, format_cupti_error("cuptiSubscribe", rc).c_str());
    return nullptr;
  }

  if (!g_callbacks_registered) {
    rc = g_api.register_callbacks(buffer_requested, buffer_completed);
    if (rc != CUPTI_SUCCESS) {
      g_api.unsubscribe(g_subscriber);
      g_subscriber = nullptr;
      PyErr_SetString(PyExc_RuntimeError, format_cupti_error("cuptiActivityRegisterCallbacks", rc).c_str());
      return nullptr;
    }
    g_callbacks_registered = true;
  }

  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_corr_to_tag.clear();
    g_kernel_spans.clear();
  }

  const CUpti_ActivityKind kinds[] = {
      CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
      CUPTI_ACTIVITY_KIND_DRIVER,
      CUPTI_ACTIVITY_KIND_RUNTIME,
      CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION,
  };
  size_t enabled_count = 0;
  for (CUpti_ActivityKind kind : kinds) {
    rc = g_api.activity_enable(kind);
    if (rc != CUPTI_SUCCESS) {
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
  cleanup_session_locked();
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
  CUptiResult rc = g_api.push_external_id(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, static_cast<uint64_t>(tag_id));
  if (rc != CUPTI_SUCCESS) {
    PyErr_SetString(PyExc_RuntimeError, format_cupti_error("cuptiActivityPushExternalCorrelationId", rc).c_str());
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
  CUptiResult rc = g_api.pop_external_id(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, &popped);
  if (rc != CUPTI_SUCCESS) {
    PyErr_SetString(PyExc_RuntimeError, format_cupti_error("cuptiActivityPopExternalCorrelationId", rc).c_str());
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject *py_flush(PyObject * /*self*/, PyObject * /*args*/) {
  if (!g_active) {
    PyErr_SetString(PyExc_RuntimeError, "CUPTI profiler session is not active");
    return nullptr;
  }

  CUptiResult rc = CUPTI_SUCCESS;
  Py_BEGIN_ALLOW_THREADS
      rc = g_api.activity_flush_all(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
  Py_END_ALLOW_THREADS if (rc != CUPTI_SUCCESS) {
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
    "humming._cupti_profiler",
    "Lightweight synchronous C++ CUPTI kernel timing profiler.",
    -1,
    kMethods,
};

} // namespace

PyMODINIT_FUNC PyInit__cupti_profiler(void) {
  return PyModule_Create(&kModule);
}
