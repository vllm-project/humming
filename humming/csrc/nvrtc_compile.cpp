#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <fcntl.h>
#include <io.h>
#include <system_error>
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <nvrtc.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

decltype(&::nvrtcAddNameExpression) p_nvrtcAddNameExpression;
decltype(&::nvrtcCompileProgram) p_nvrtcCompileProgram;
decltype(&::nvrtcCreateProgram) p_nvrtcCreateProgram;
decltype(&::nvrtcDestroyProgram) p_nvrtcDestroyProgram;
decltype(&::nvrtcGetCUBIN) p_nvrtcGetCUBIN;
decltype(&::nvrtcGetCUBINSize) p_nvrtcGetCUBINSize;
decltype(&::nvrtcGetErrorString) p_nvrtcGetErrorString;
decltype(&::nvrtcGetPTX) p_nvrtcGetPTX;
decltype(&::nvrtcGetPTXSize) p_nvrtcGetPTXSize;
decltype(&::nvrtcGetProgramLog) p_nvrtcGetProgramLog;
decltype(&::nvrtcGetProgramLogSize) p_nvrtcGetProgramLogSize;
decltype(&::nvrtcVersion) p_nvrtcVersion;

// Optional CUDA 12.8+ PCH APIs; typed explicitly so older nvrtc.h headers compile cleanly.
using FnNvrtcGetPCHCreateStatus = nvrtcResult (*)(nvrtcProgram);
using FnNvrtcGetPCHHeapSizeRequired = nvrtcResult (*)(nvrtcProgram, size_t *);
using FnNvrtcSetPCHHeapSize = nvrtcResult (*)(size_t);
constexpr int kNvrtcErrorPchCreateHeapExhausted = 14;

FnNvrtcGetPCHCreateStatus p_nvrtcGetPCHCreateStatus = nullptr;
FnNvrtcGetPCHHeapSizeRequired p_nvrtcGetPCHHeapSizeRequired = nullptr;
FnNvrtcSetPCHHeapSize p_nvrtcSetPCHHeapSize = nullptr;

#define nvrtcAddNameExpression p_nvrtcAddNameExpression
#define nvrtcCompileProgram p_nvrtcCompileProgram
#define nvrtcCreateProgram p_nvrtcCreateProgram
#define nvrtcDestroyProgram p_nvrtcDestroyProgram
#define nvrtcGetCUBIN p_nvrtcGetCUBIN
#define nvrtcGetCUBINSize p_nvrtcGetCUBINSize
#define nvrtcGetErrorString p_nvrtcGetErrorString
#define nvrtcGetPTX p_nvrtcGetPTX
#define nvrtcGetPTXSize p_nvrtcGetPTXSize
#define nvrtcGetProgramLog p_nvrtcGetProgramLog
#define nvrtcGetProgramLogSize p_nvrtcGetProgramLogSize
#define nvrtcVersion p_nvrtcVersion

void die(const std::string &msg) {
  std::fprintf(stderr, "nvrtc_compile: %s\n", msg.c_str());
  std::exit(2);
}

#ifdef _WIN32
using LibraryHandle = HMODULE;

std::string to_utf8(const wchar_t *value) {
  int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value, -1, nullptr, 0, nullptr, nullptr);
  if (size == 0)
    die("cannot encode argument as UTF-8: " + std::system_category().message(GetLastError()));
  std::string result(size, '\0');
  if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value, -1, result.data(), size, nullptr, nullptr) == 0)
    die("cannot encode argument as UTF-8: " + std::system_category().message(GetLastError()));
  result.pop_back();
  return result;
}
#else
using LibraryHandle = void *;
#endif

template <typename T>
void load_symbol(LibraryHandle library, T &symbol, const char *name) {
#ifdef _WIN32
  symbol = reinterpret_cast<T>(GetProcAddress(library, name));
  if (symbol == nullptr)
    die(std::string("cannot load ") + name + ": " + std::system_category().message(GetLastError()));
#else
  symbol = reinterpret_cast<T>(dlsym(library, name));
  if (symbol == nullptr) die(std::string("cannot load ") + name + ": " + dlerror());
#endif
}

template <typename T>
void try_load_symbol(LibraryHandle library, T &symbol, const char *name) {
#ifdef _WIN32
  symbol = reinterpret_cast<T>(GetProcAddress(library, name));
#else
  symbol = reinterpret_cast<T>(dlsym(library, name));
#endif
}

bool has_pch_support() {
  return p_nvrtcGetPCHCreateStatus != nullptr &&
         p_nvrtcGetPCHHeapSizeRequired != nullptr &&
         p_nvrtcSetPCHHeapSize != nullptr;
}

void load_nvrtc(const std::string &configured_path) {
#ifdef _WIN32
  auto wide_path = std::filesystem::absolute(std::filesystem::u8path(configured_path));
  // NVRTC loads its builtins later, so keep this directory available for the process lifetime.
  if (!SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS))
    die("cannot configure DLL search: " + std::system_category().message(GetLastError()));
  if (AddDllDirectory(wide_path.parent_path().c_str()) == nullptr)
    die("cannot add NVRTC DLL directory: " + std::system_category().message(GetLastError()));
  LibraryHandle library = LoadLibraryExW(
      wide_path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  if (library == nullptr)
    die("cannot load NVRTC from " + configured_path + ": " + std::system_category().message(GetLastError()));
#else
  void *library = dlopen(configured_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (library == nullptr)
    die("cannot load NVRTC from " + configured_path + ": " + dlerror());
#endif
  load_symbol(library, p_nvrtcAddNameExpression, "nvrtcAddNameExpression");
  load_symbol(library, p_nvrtcCompileProgram, "nvrtcCompileProgram");
  load_symbol(library, p_nvrtcCreateProgram, "nvrtcCreateProgram");
  load_symbol(library, p_nvrtcDestroyProgram, "nvrtcDestroyProgram");
  load_symbol(library, p_nvrtcGetCUBIN, "nvrtcGetCUBIN");
  load_symbol(library, p_nvrtcGetCUBINSize, "nvrtcGetCUBINSize");
  load_symbol(library, p_nvrtcGetErrorString, "nvrtcGetErrorString");
  load_symbol(library, p_nvrtcGetPTX, "nvrtcGetPTX");
  load_symbol(library, p_nvrtcGetPTXSize, "nvrtcGetPTXSize");
  load_symbol(library, p_nvrtcGetProgramLog, "nvrtcGetProgramLog");
  load_symbol(library, p_nvrtcGetProgramLogSize, "nvrtcGetProgramLogSize");
  try_load_symbol(library, p_nvrtcGetPCHCreateStatus, "nvrtcGetPCHCreateStatus");
  try_load_symbol(library, p_nvrtcGetPCHHeapSizeRequired, "nvrtcGetPCHHeapSizeRequired");
  try_load_symbol(library, p_nvrtcSetPCHHeapSize, "nvrtcSetPCHHeapSize");
#ifndef _WIN32
  load_symbol(library, p_nvrtcVersion, "nvrtcVersion");
  // NVRTC dlopens libnvrtc-builtins by soname while compiling, and the pip wheel's libnvrtc has no
  // RUNPATH. Preload the builtins next to libnvrtc so that lookup finds the loaded copy. If they are
  // not there, NVRTC searches as before and reports its own error.
  int major = 0, minor = 0;
  std::error_code ec;
  auto lib_dir = std::filesystem::canonical(configured_path, ec).parent_path();
  if (!ec && nvrtcVersion(&major, &minor) == NVRTC_SUCCESS) {
    auto builtins = lib_dir / ("libnvrtc-builtins.so." + std::to_string(major) + "." + std::to_string(minor));
    if (std::filesystem::exists(builtins, ec) && !ec) dlopen(builtins.c_str(), RTLD_NOW | RTLD_LOCAL);
  }
#endif
}

bool read_file(const std::string &path, std::string &out, std::string &err) {
  std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
  if (!f) {
    err = "nvrtc_compile: cannot open " + path + "\n";
    return false;
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

bool write_file(const std::string &path, const void *data, size_t size, std::string &err) {
  std::ofstream f(std::filesystem::u8path(path), std::ios::binary);
  if (!f) {
    err = "nvrtc_compile: cannot write " + path + "\n";
    return false;
  }
  f.write(static_cast<const char *>(data), size);
  if (!f) {
    err = "nvrtc_compile: failed writing " + path + "\n";
    return false;
  }
  return true;
}

struct Args {
  std::string nvrtc_path;
  std::string input;
  std::string output;
  std::string log_path;
  std::string pch_file;
  bool emit_ptx = false;
  bool is_worker_mode = false;
  std::vector<std::string> name_exprs;
  std::vector<std::pair<std::string, std::string>> headers; // name -> file path
  std::vector<std::string> nvrtc_flags;
};

bool parse_args(const std::vector<std::string> &argv, bool require_io, Args &a, std::string &err) {
  size_t i = 1;
  auto need = [&](const char *opt, std::string &dst) -> bool {
    if (i + 1 >= argv.size()) {
      err = std::string("nvrtc_compile: missing value for ") + opt + "\n";
      return false;
    }
    dst = argv[++i];
    return true;
  };
  for (; i < argv.size(); ++i) {
    std::string s = argv[i];
    if (s == "--") {
      ++i;
      break;
    } else if (s == "--worker") {
      a.is_worker_mode = true;
    } else if (s == "--nvrtc-path") {
      if (!need("--nvrtc-path", a.nvrtc_path)) return false;
    } else if (s == "-i" || s == "--input") {
      if (!need("--input", a.input)) return false;
    } else if (s == "-o" || s == "--output") {
      if (!need("--output", a.output)) return false;
    } else if (s == "--log") {
      if (!need("--log", a.log_path)) return false;
    } else if (s == "--pch-file") {
      if (!need("--pch-file", a.pch_file)) return false;
    } else if (s == "--ptx") {
      a.emit_ptx = true;
    } else if (s == "--name-expression") {
      std::string v;
      if (!need("--name-expression", v)) return false;
      a.name_exprs.push_back(std::move(v));
    } else if (s == "--header") {
      std::string v;
      if (!need("--header", v)) return false;
      auto eq = v.find('=');
      if (eq == std::string::npos) {
        err = "nvrtc_compile: --header expects NAME=PATH\n";
        return false;
      }
      a.headers.emplace_back(v.substr(0, eq), v.substr(eq + 1));
    } else if (s == "-h" || s == "--help") {
      std::printf(
          "Usage: nvrtc_compile --input X.cu --output Y.cubin "
          "[--nvrtc-path PATH] [--ptx] [--log path] [--pch-file path] "
          "[--name-expression EXPR ...] [--header NAME=PATH ...] "
          "-- <nvrtc flag> ...\n"
          "       nvrtc_compile --worker --nvrtc-path PATH\n");
      std::exit(0);
    } else {
      err = "nvrtc_compile: unknown option: " + s + "\n";
      return false;
    }
  }
  for (; i < argv.size(); ++i)
    a.nvrtc_flags.emplace_back(argv[i]);
  if (require_io) {
    if (a.input.empty()) {
      err = "nvrtc_compile: --input is required\n";
      return false;
    }
    if (a.output.empty()) {
      err = "nvrtc_compile: --output is required\n";
      return false;
    }
  }
  return true;
}

struct WorkerPchState {
  std::string active_pch_file;

  void remove_file_quiet(const std::string &path) {
    if (path.empty()) return;
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(path), ec);
  }

  void clear() {
    remove_file_quiet(active_pch_file);
    active_pch_file.clear();
  }

  ~WorkerPchState() { clear(); }
};

struct ProgramGuard {
  nvrtcProgram prog = nullptr;

  ~ProgramGuard() {
    if (prog != nullptr) nvrtcDestroyProgram(&prog);
  }
};

#ifdef _WIN32
bool has_non_ascii(const std::string &value) {
  return std::any_of(value.begin(), value.end(), [](unsigned char c) { return c >= 0x80; });
}
#endif

bool parse_non_negative_int(const std::string &text, long &out_value) {
  if (text.empty()) return false;
  errno = 0;
  char *end = nullptr;
  long value = std::strtol(text.c_str(), &end, 10);
  if (errno == ERANGE || end != text.c_str() + text.size() || value < 0) {
    return false;
  }
  out_value = value;
  return true;
}

int run_compile_once(
    const Args &args,
    const std::string &src,
    const std::vector<const char *> &header_names_c,
    const std::vector<const char *> &header_sources_c,
    const std::string &pch_flag,
    bool is_creating_pch,
    std::string &out_log,
    bool &pch_created_ok,
    size_t &pch_required_heap) {
  pch_created_ok = false;
  pch_required_heap = 0;

  const char *program_name = args.input.c_str();
#ifdef _WIN32
  // NVRTC's in-memory source lookup rejects non-ASCII program names on Windows.
  if (has_non_ascii(args.input)) program_name = nullptr;
#endif
  ProgramGuard guard;
  nvrtcResult r = nvrtcCreateProgram(
      &guard.prog, src.c_str(), program_name,
      static_cast<int>(header_names_c.size()),
      header_sources_c.empty() ? nullptr : header_sources_c.data(),
      header_names_c.empty() ? nullptr : header_names_c.data());
  if (r != NVRTC_SUCCESS) {
    out_log = std::string("nvrtc_compile: nvrtcCreateProgram failed: ") + nvrtcGetErrorString(r) + "\n";
    return 2;
  }

  for (const auto &e : args.name_exprs) {
    r = nvrtcAddNameExpression(guard.prog, e.c_str());
    if (r != NVRTC_SUCCESS) {
      out_log = std::string("nvrtc_compile: nvrtcAddNameExpression failed: ") + nvrtcGetErrorString(r) + "\n";
      return 2;
    }
  }

  std::vector<const char *> opts;
  opts.reserve(args.nvrtc_flags.size() + 1);
  for (const auto &f : args.nvrtc_flags)
    opts.push_back(f.c_str());
  if (!pch_flag.empty()) opts.push_back(pch_flag.c_str());

  nvrtcResult compile_r = nvrtcCompileProgram(
      guard.prog, static_cast<int>(opts.size()), opts.empty() ? nullptr : opts.data());

  size_t log_size = 0;
  nvrtcGetProgramLogSize(guard.prog, &log_size);
  out_log.assign(log_size, '\0');
  if (log_size > 0) nvrtcGetProgramLog(guard.prog, out_log.data());
  if (!out_log.empty() && out_log.back() == '\0') out_log.pop_back();

  if (is_creating_pch && has_pch_support()) {
    nvrtcResult pch_status = p_nvrtcGetPCHCreateStatus(guard.prog);
    if (pch_status == NVRTC_SUCCESS) {
      pch_created_ok = true;
    } else if (static_cast<int>(pch_status) == kNvrtcErrorPchCreateHeapExhausted) {
      size_t required = 0;
      if (p_nvrtcGetPCHHeapSizeRequired(guard.prog, &required) == NVRTC_SUCCESS) {
        pch_required_heap = required;
      }
    }
  }

  if (compile_r != NVRTC_SUCCESS) {
    out_log += "\nnvrtc_compile: compile failed for " + args.input + ": " + nvrtcGetErrorString(compile_r) + "\n";
    return 1;
  }

  std::string io_err;
  size_t out_size = 0;
  if (args.emit_ptx) {
    r = nvrtcGetPTXSize(guard.prog, &out_size);
    if (r != NVRTC_SUCCESS) {
      out_log += std::string("\nnvrtc_compile: nvrtcGetPTXSize failed: ") + nvrtcGetErrorString(r) + "\n";
      return 2;
    }
    std::string buf(out_size, '\0');
    r = nvrtcGetPTX(guard.prog, buf.data());
    if (r != NVRTC_SUCCESS) {
      out_log += std::string("\nnvrtc_compile: nvrtcGetPTX failed: ") + nvrtcGetErrorString(r) + "\n";
      return 2;
    }
    while (!buf.empty() && buf.back() == '\0') {
      buf.pop_back();
    }
    if (!write_file(args.output, buf.data(), buf.size(), io_err)) {
      out_log += io_err;
      return 2;
    }
  } else {
    r = nvrtcGetCUBINSize(guard.prog, &out_size);
    if (r != NVRTC_SUCCESS) {
      out_log += std::string("\nnvrtc_compile: nvrtcGetCUBINSize failed: ") + nvrtcGetErrorString(r) + "\n";
      return 2;
    }
    if (out_size == 0) {
      out_log += "nvrtc_compile: empty CUBIN (missing --gpu-architecture=sm_XX?)\n";
      return 1;
    }
    std::string buf(out_size, '\0');
    r = nvrtcGetCUBIN(guard.prog, buf.data());
    if (r != NVRTC_SUCCESS) {
      out_log += std::string("\nnvrtc_compile: nvrtcGetCUBIN failed: ") + nvrtcGetErrorString(r) + "\n";
      return 2;
    }
    if (!write_file(args.output, buf.data(), out_size, io_err)) {
      out_log += io_err;
      return 2;
    }
  }

  return 0;
}

int compile_job(const Args &args, WorkerPchState *pch_state, std::string &out_log) {
  std::string src;
  if (!read_file(args.input, src, out_log)) return 2;

  std::vector<std::string> header_contents;
  header_contents.reserve(args.headers.size());
  std::vector<const char *> header_names_c;
  std::vector<const char *> header_sources_c;
  header_names_c.reserve(args.headers.size());
  header_sources_c.reserve(args.headers.size());
  for (const auto &[name, path] : args.headers) {
    std::string content;
    if (!read_file(path, content, out_log)) return 2;
    header_contents.push_back(std::move(content));
    header_names_c.push_back(name.c_str());
    header_sources_c.push_back(header_contents.back().c_str());
  }

  std::string pch_flag;
  bool is_using_pch = false;
  bool is_creating_pch = false;
  bool can_use_pch = pch_state != nullptr && !args.pch_file.empty() && has_pch_support();
#ifdef _WIN32
  can_use_pch = can_use_pch && !has_non_ascii(args.pch_file);
#endif
  if (can_use_pch) {
    std::error_code ec;
    if (pch_state->active_pch_file == args.pch_file &&
        std::filesystem::exists(std::filesystem::u8path(args.pch_file), ec) && !ec) {
      pch_flag = "--use-pch=" + args.pch_file;
      is_using_pch = true;
    } else {
      pch_state->clear();
      auto parent = std::filesystem::u8path(args.pch_file).parent_path();
      if (!parent.empty()) std::filesystem::create_directories(parent, ec);
      if (!ec) {
        pch_flag = "--create-pch=" + args.pch_file;
        is_creating_pch = true;
      }
    }
  }

  bool pch_created_ok = false;
  size_t pch_required_heap = 0;
  int rc = run_compile_once(
      args, src, header_names_c, header_sources_c, pch_flag, is_creating_pch,
      out_log, pch_created_ok, pch_required_heap);

  if (is_creating_pch) {
    if (pch_created_ok) {
      pch_state->active_pch_file = args.pch_file;
    } else {
      pch_state->remove_file_quiet(args.pch_file);
      if (pch_required_heap > 0 && has_pch_support()) {
        // Resize PCH heap only after nvrtcDestroyProgram has released the active program.
        size_t target_heap = pch_required_heap + pch_required_heap / 4;
        p_nvrtcSetPCHHeapSize(target_heap);
      }
    }
  } else if (is_using_pch && rc == 1) {
    // If a cached PCH ever fails to load/apply, discard it and retry once without PCH.
    pch_state->clear();
    rc = run_compile_once(
        args, src, header_names_c, header_sources_c, "", false,
        out_log, pch_created_ok, pch_required_heap);
  }

  if (!args.log_path.empty()) {
    std::string io_err;
    if (!write_file(args.log_path, out_log.data(), out_log.size(), io_err)) {
      out_log += io_err;
      if (rc == 0) rc = 2;
    }
  }
  return rc;
}

bool read_worker_request(std::vector<std::string> &job_argv) {
  job_argv.clear();
  std::string count_line;
  if (!std::getline(std::cin, count_line)) return false;
  if (!count_line.empty() && count_line.back() == '\r') count_line.pop_back();

  long count = 0;
  if (!parse_non_negative_int(count_line, count) || count <= 0) return false;

  job_argv.reserve(static_cast<size_t>(count) + 1);
  job_argv.emplace_back("nvrtc_compile");
  for (long i = 0; i < count; ++i) {
    std::string len_line;
    if (!std::getline(std::cin, len_line)) return false;
    if (!len_line.empty() && len_line.back() == '\r') len_line.pop_back();
    long len = 0;
    if (!parse_non_negative_int(len_line, len)) return false;
    std::string arg(static_cast<size_t>(len), '\0');
    if (len > 0) {
      std::cin.read(arg.data(), len);
      if (!std::cin) return false;
    }
    job_argv.push_back(std::move(arg));
  }
  return true;
}

int run_worker_loop() {
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  WorkerPchState pch_state;
  std::vector<std::string> job_argv;
  while (read_worker_request(job_argv)) {
    Args job_args;
    std::string out_log;
    int rc = 0;
    if (!parse_args(job_argv, /*require_io=*/true, job_args, out_log)) {
      rc = 2;
    } else {
      rc = compile_job(job_args, &pch_state, out_log);
    }
    std::cout << rc << " " << out_log.size() << "\n";
    if (!out_log.empty()) {
      std::cout.write(out_log.data(), static_cast<std::streamsize>(out_log.size()));
    }
    std::cout.flush();
    if (!std::cout) break;
  }
  return 0;
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
  std::vector<std::string> arguments;
  arguments.reserve(argc);
  for (int i = 0; i < argc; ++i)
    arguments.push_back(to_utf8(argv[i]));
#else
int main(int argc, char **argv) {
  std::vector<std::string> arguments(argv, argv + argc);
#endif
  Args args;
  std::string parse_err;
  if (!parse_args(arguments, /*require_io=*/false, args, parse_err)) {
    std::fwrite(parse_err.data(), 1, parse_err.size(), stderr);
    return 2;
  }
  if (args.nvrtc_path.empty()) die("--nvrtc-path is required");
  load_nvrtc(args.nvrtc_path);

  if (args.is_worker_mode) {
    return run_worker_loop();
  }

  if (args.input.empty()) die("--input is required");
  if (args.output.empty()) die("--output is required");

  std::string out_log;
  int rc = compile_job(args, /*pch_state=*/nullptr, out_log);
  if (!out_log.empty()) std::fwrite(out_log.data(), 1, out_log.size(), stderr);
  return rc;
}
