// Prism flag-sync: a host-node-free GPU <-> CPU handshake for the CPU (cold) MoE path in decode graphs.
//
// Why: each cudaLaunchHostFunc node waits for the CUDA driver's callback thread to wake up. That thread
// sleeps between nodes and runs on the server's few pinned CPUs. Measured on olive2 (Xeon 6741P, governor
// powersave): ~30 us per host node when those CPUs are busy, 130-290 us when they idle long enough for the
// idle governor to pick C6/C6P (exit latency 170/210 us). The submit node then adds a second futex wakeup
// (TaskQueue worker, also on the server CPUs) and the sync node a third (notify_all back to the callback
// thread). Four host nodes per MoE layer, every decode step.
//
// Protocol (one outstanding request at a time, enforced by stream order):
//   GPU   signal(site): write32(done, 0); write32(ready, site)     [stream memops, capturable in graphs]
//   CPU   coordinator busy-polls ready; on v != 0: ready = 0; run site v's tasks inline; done = v (release)
//   GPU   wait(site):   wait32(done == site)                       [stream memop]
// A site is a fixed list of kt (fn, args) tasks registered once (at capture time); its id is baked into the
// graph as a memop constant. The GPU resets done before each doorbell, so the same site id can be rung
// back to back. The coordinator clears ready before it publishes done, and the GPU rings the next doorbell
// only after it has seen done, so there is no lost or double doorbell.
//
// The coordinator spins (pause) for spin_us after its last doorbell, then polls with idle_sleep_us sleeps,
// so an idle server does not burn a core. It should own a core that no kt worker and no server thread uses.
//
// Watchdog (KT_FLAG_TIMEOUT_MS, default 10000; 0 = off): a separate thread checks every ~50 ms. If a doorbell
// stays unanswered, or one site runs, longer than the timeout, it logs an error and writes done itself so the
// GPU stream cannot hang forever (that step's partial is then undefined; errors are counted). A late
// coordinator write of the same id afterwards is harmless: the GPU resets done and waits for a new id.
// The stuck task is not cancelled. A watchdog release, like a task exception, is therefore fatal for a
// server: the sglang side polls stats()/take_last_error() and shuts the server down on any error.
//
// Start-up probe (probe_device): stream memops are not usable under every driver model (some vGPU set-ups,
// old drivers). Before any graph is captured the caller rings a registered no-op site on a private stream
// with the same memops and waits for the coordinator's answer, bounded by a timeout; on failure it stops
// the coordinator and keeps the host-node path. A timed-out probe answers the doorbell from the host so no
// wait memop stays pending; if the stream still does not drain, the flag words are leaked rather than freed
// under a possibly pending GPU write.
//
// The round trip alone decides. Device attributes are only reported (in the failure reason and in the
// probe's one-line log): the 32-bit v2 memops kt calls (cuStreamWriteValue32_v2 / cuStreamWaitValue32_v2)
// have no capability attribute of their own. CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1 (92) and the
// other *_V1 attributes (93, 94) describe the deprecated v1 memop API and read 0 on drivers where the v2
// round trip works (seen with driver 590.48.01, CUDA 13.1); 122 and 123 cover only the 64-bit and
// WAIT_VALUE_NOR variants, which flag-sync does not use.
//
// device_flags=false allocates the two words in ordinary memory: the protocol can then be driven from the
// host (ring_host/wait_host) for CPU-only tests and micro-benchmarks, without a CUDA context.
#ifndef CPUINFER_FLAG_SYNC_H
#define CPUINFER_FLAG_SYNC_H

#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <tuple>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace prism_flag {

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#endif
}

inline int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

struct Site {
  std::vector<std::pair<void (*)(void*), void*>> tasks;
};

// Driver entry points, resolved with dlsym so the build needs neither libcuda at link time nor a
// particular cudart (kt links cudart statically; torch uses its own). Values of the CUDA enums are
// fixed by the driver ABI.
struct Driver {
  using PfnMemHostAlloc = int (*)(void**, size_t, unsigned int);
  using PfnMemFreeHost = int (*)(void*);
  using PfnMemHostGetDevicePointer = int (*)(unsigned long long*, void*, unsigned int);
  using PfnStreamValue32 = int (*)(void*, unsigned long long, unsigned int, unsigned int);
  using PfnStreamCreate = int (*)(void**, unsigned int);
  using PfnStream = int (*)(void*);
  using PfnCtxGetDevice = int (*)(int*);
  using PfnDeviceGetAttribute = int (*)(int*, int, int);
  static constexpr unsigned int kMemHostAllocPortable = 0x01;
  static constexpr unsigned int kMemHostAllocDeviceMap = 0x02;
  static constexpr unsigned int kStreamWaitValueEq = 0x1;
  static constexpr unsigned int kStreamWriteValueDefault = 0x0;
  static constexpr unsigned int kStreamNonBlocking = 0x1;          // CU_STREAM_NON_BLOCKING
  static constexpr int kErrorNotReady = 600;                       // CUDA_ERROR_NOT_READY
  // memop-related CUdevice_attribute values, reported by the probe (informational, see the header)
  static constexpr std::pair<int, const char*> kMemOpAttrs[] = {
      {92, "CAN_USE_STREAM_MEM_OPS_V1"},  {93, "CAN_USE_64_BIT_STREAM_MEM_OPS_V1"},
      {94, "CAN_USE_STREAM_WAIT_VALUE_NOR_V1"}, {98, "CAN_FLUSH_REMOTE_WRITES"},
      {122, "CAN_USE_64_BIT_STREAM_MEM_OPS"}, {123, "CAN_USE_STREAM_WAIT_VALUE_NOR"}};

  PfnMemHostAlloc mem_host_alloc = nullptr;
  PfnMemFreeHost mem_free_host = nullptr;
  PfnMemHostGetDevicePointer mem_host_get_device_pointer = nullptr;
  PfnStreamValue32 stream_write_value32 = nullptr;
  PfnStreamValue32 stream_wait_value32 = nullptr;
  // probe only (optional: a missing one makes the probe fail, not start())
  PfnStreamCreate stream_create = nullptr;
  PfnStream stream_query = nullptr;
  PfnStream stream_destroy = nullptr;
  PfnCtxGetDevice ctx_get_device = nullptr;
  PfnDeviceGetAttribute device_get_attribute = nullptr;

  static Driver& get() {
    static Driver d = load();
    return d;
  }
  bool ok() const {
    return mem_host_alloc && mem_free_host && mem_host_get_device_pointer && stream_write_value32 &&
           stream_wait_value32;
  }

 private:
  static void* sym(void* h, const char* a, const char* b) {
    void* p = dlsym(h, a);
    return p ? p : (b ? dlsym(h, b) : nullptr);
  }
  static Driver load() {
    Driver d;
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_NOW);
    if (!h) return d;
    d.mem_host_alloc = (PfnMemHostAlloc)sym(h, "cuMemHostAlloc", nullptr);
    d.mem_free_host = (PfnMemFreeHost)sym(h, "cuMemFreeHost", nullptr);
    d.mem_host_get_device_pointer =
        (PfnMemHostGetDevicePointer)sym(h, "cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer");
    d.stream_write_value32 = (PfnStreamValue32)sym(h, "cuStreamWriteValue32_v2", "cuStreamWriteValue32");
    d.stream_wait_value32 = (PfnStreamValue32)sym(h, "cuStreamWaitValue32_v2", "cuStreamWaitValue32");
    d.stream_create = (PfnStreamCreate)sym(h, "cuStreamCreate", nullptr);
    d.stream_query = (PfnStream)sym(h, "cuStreamQuery", nullptr);
    d.stream_destroy = (PfnStream)sym(h, "cuStreamDestroy_v2", "cuStreamDestroy");
    d.ctx_get_device = (PfnCtxGetDevice)sym(h, "cuCtxGetDevice", nullptr);
    d.device_get_attribute = (PfnDeviceGetAttribute)sym(h, "cuDeviceGetAttribute", nullptr);
    return d;
  }
};

class FlagSync {
 public:
  using Runner = std::function<void(const Site&)>;
  static constexpr size_t kWordStride = 16;  // ready and done on separate 64-byte lines (16 x u32)

  FlagSync() {
    const char* cap = std::getenv("KT_FLAG_MAX_SITES");
    capacity_ = cap ? (size_t)std::strtoull(cap, nullptr, 10) : (size_t)65536;
    if (capacity_ == 0) capacity_ = 65536;
    sites_.reset(new Site[capacity_]);
  }
  ~FlagSync() { stop(); }
  FlagSync(const FlagSync&) = delete;
  FlagSync& operator=(const FlagSync&) = delete;

  void start(int coord_cpu, int64_t spin_us, int64_t idle_sleep_us, bool device_flags, Runner runner) {
    if (thread_.joinable()) throw std::runtime_error("flag_sync: already started");
    alloc_words_(device_flags);
    __atomic_store_n(ready_, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(done_, 0u, __ATOMIC_RELEASE);
    spin_ns_ = spin_us < 0 ? 0 : spin_us * 1000;
    sleep_ns_ = idle_sleep_us < 1 ? 1000 : idle_sleep_us * 1000;
    coord_cpu_ = coord_cpu;
    runner_ = std::move(runner);
    stop_.store(false, std::memory_order_release);
    thread_ = std::thread([this] { loop_(); });
    const char* to = std::getenv("KT_FLAG_TIMEOUT_MS");
    timeout_ns_ = (to ? std::strtoll(to, nullptr, 10) : 10000LL) * 1000000LL;
    if (timeout_ns_ > 0) watchdog_ = std::thread([this] { watchdog_loop_(); });
  }

  void stop() {
    if (!thread_.joinable()) return;
    stop_.store(true, std::memory_order_release);
    thread_.join();
    if (watchdog_.joinable()) watchdog_.join();
    free_words_();
  }

  bool running() const { return thread_.joinable(); }

  uint32_t register_site(Site site) {
    std::lock_guard<std::mutex> g(reg_mu_);
    size_t n = count_.load(std::memory_order_relaxed);
    if (n >= capacity_) throw std::runtime_error("flag_sync: site table full (raise KT_FLAG_MAX_SITES)");
    sites_[n] = std::move(site);
    count_.store(n + 1, std::memory_order_release);  // publish after the slot is written
    return (uint32_t)(n + 1);                         // id 0 means "no doorbell"
  }

  // ── GPU side: stream memops (capturable into CUDA graphs) ──────────────────────────────────
  void signal(intptr_t stream, uint32_t site) {
    check_site_(site);
    require_device_();
    auto& d = Driver::get();
    // done = 0 first (no barrier needed: nothing before it is published by it), then the doorbell with
    // the default memory barrier so every earlier D2H copy on this stream is visible to the CPU first.
    check_cu_(d.stream_write_value32((void*)stream, done_dev_, 0u, Driver::kStreamWriteValueDefault),
              "cuStreamWriteValue32(done)");
    check_cu_(d.stream_write_value32((void*)stream, ready_dev_, site, Driver::kStreamWriteValueDefault),
              "cuStreamWriteValue32(ready)");
  }
  void wait(intptr_t stream, uint32_t site) {
    check_site_(site);
    require_device_();
    auto& d = Driver::get();
    check_cu_(d.stream_wait_value32((void*)stream, done_dev_, site, Driver::kStreamWaitValueEq),
              "cuStreamWaitValue32(done)");
  }

  // ── start-up probe: one real GPU round trip on a private stream, bounded by timeout_ms ────────
  // Returns "" when it completed, else the reason. Needs a running coordinator with device flags and the
  // CUDA context current on the calling thread. Never leaves a wait memop pending (see the header). The
  // round trip uses the production flag words (cuMemHostAlloc, device-mapped) and the production
  // signal()/wait() calls; device attributes are reported, never decisive.
  std::string probe_device(int64_t timeout_ms) {
    if (!running()) return "coordinator not started";
    if (!device_flags_) return "started with device_flags=false (host-only flags)";
    auto& d = Driver::get();
    if (!d.stream_create || !d.stream_query || !d.stream_destroy)
      return "libcuda entry points cuStreamCreate/cuStreamQuery/cuStreamDestroy not found";
    const std::string attrs = memop_attributes_();
    if (probe_site_ == 0) probe_site_ = register_site(Site{});  // no tasks: the coordinator only answers
    const uint32_t site = probe_site_;
    const int64_t start = now_ns();
    std::string why = round_trip_(site, timeout_ms);
    if (why.empty()) {
      fprintf(stderr, "[kt flag_sync] probe: GPU stream-memop round trip ok (%.0f us); %s\n",
              (now_ns() - start) / 1e3, attrs.c_str());
      return why;
    }
    // A memop the driver rejects returns an error at enqueue (not sticky) and a timeout is answered from the
    // host, so neither should leave the context unusable. An asynchronous fault would; report it rather than
    // let the host-node fallback fail later without a hint.
    const int health = context_health_();
    if (health != 0)
      why += "; the CUDA context reports CUresult " + std::to_string(health) +
             " afterwards (sticky error: this process cannot use the GPU)";
    return why + " (" + attrs + ")";
  }

 private:
  // "device attributes (informational): NAME(num)=v ..." for the current context's device
  std::string memop_attributes_() const {
    auto& d = Driver::get();
    int dev = 0;
    if (!d.ctx_get_device || !d.device_get_attribute || d.ctx_get_device(&dev) != 0)
      return "device attributes unavailable";
    std::string out = "device attributes (informational):";
    for (const auto& a : Driver::kMemOpAttrs) {
      int v = 0;
      const int rc = d.device_get_attribute(&v, a.first, dev);
      out += std::string(" ") + a.second + "(" + std::to_string(a.first) + ")=" +
             (rc == 0 ? std::to_string(v) : "err" + std::to_string(rc));
    }
    return out;
  }

  // CUresult of a no-op on a fresh stream: 0 when the context is usable, else its (sticky) error
  int context_health_() const {
    auto& d = Driver::get();
    void* s = nullptr;
    int rc = d.stream_create(&s, Driver::kStreamNonBlocking);
    if (rc != 0) return rc;
    rc = d.stream_query(s);
    d.stream_destroy(s);
    return rc;
  }

  // signal + wait on a private stream, polled until it drains, fails, or timeout_ms passes
  std::string round_trip_(uint32_t site, int64_t timeout_ms) {
    auto& d = Driver::get();
    void* s = nullptr;
    int rc = d.stream_create(&s, Driver::kStreamNonBlocking);
    if (rc != 0) return "cuStreamCreate failed, CUresult " + std::to_string(rc);
    std::string why;
    try {
      signal((intptr_t)s, site);
      wait((intptr_t)s, site);
    } catch (const std::exception& e) {
      why = e.what();
    }
    const int64_t limit = (timeout_ms > 0 ? timeout_ms : 1) * 1000000LL;
    bool drained = false;
    for (const int64_t t0 = now_ns();;) {
      rc = d.stream_query(s);
      if (rc == 0) {
        drained = true;
        break;
      }
      if (rc != Driver::kErrorNotReady) {
        if (why.empty()) why = "cuStreamQuery failed, CUresult " + std::to_string(rc);
        drained = true;  // not pending: the stream reported an error
        break;
      }
      if (now_ns() - t0 > limit) {
        if (why.empty()) why = "GPU round trip did not complete within " + std::to_string(timeout_ms) + " ms";
        break;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    if (!drained) {
      // answer from the host so the pending wait (done == site) can finish; repeat in case the GPU's
      // done = 0 write lands after ours
      for (const int64_t t0 = now_ns(); now_ns() - t0 < limit;) {
        __atomic_store_n(ready_, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(done_, site, __ATOMIC_RELEASE);
        if (d.stream_query(s) != Driver::kErrorNotReady) {
          drained = true;
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      if (!drained) {
        leak_words_ = true;  // never free the words while the GPU may still write them
        why += "; the probe stream did not drain (flag words leaked)";
      }
    }
    d.stream_destroy(s);  // returns at once; a still pending stream is released when it drains
    return why;
  }

 public:
  // ── host side: the same protocol driven by a CPU thread (tests, CPU-only micro-benchmarks) ──
  void ring_host(uint32_t site) {
    check_site_(site);
    if (!running()) throw std::runtime_error("flag_sync: not started");
    __atomic_store_n(done_, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(ready_, site, __ATOMIC_RELEASE);
  }
  // spin until done == site; returns false on timeout (timeout_us <= 0: wait forever)
  bool wait_host(uint32_t site, int64_t timeout_us) const {
    const int64_t t0 = now_ns();
    while (__atomic_load_n(done_, __ATOMIC_ACQUIRE) != site) {
      cpu_relax();
      if (timeout_us > 0 && now_ns() - t0 > timeout_us * 1000) return false;
    }
    return true;
  }

  // (served doorbells, errors, registered sites)
  std::tuple<uint64_t, uint64_t, uint64_t> stats() const {
    return {served_.load(std::memory_order_relaxed), errors_.load(std::memory_order_relaxed),
            (uint64_t)count_.load(std::memory_order_relaxed)};
  }
  std::string take_last_error() {
    std::lock_guard<std::mutex> g(err_mu_);
    std::string e = std::move(last_error_);
    last_error_.clear();
    return e;
  }
  intptr_t ready_ptr() const { return (intptr_t)ready_; }
  intptr_t done_ptr() const { return (intptr_t)done_; }
  int coord_cpu() const { return coord_cpu_; }
  bool device_flags() const { return device_flags_; }

 private:
  void loop_() {
    if (coord_cpu_ >= 0) {
      cpu_set_t s;
      CPU_ZERO(&s);
      CPU_SET(coord_cpu_, &s);
      if (sched_setaffinity(0, sizeof(s), &s) != 0) {
        fprintf(stderr, "[kt flag_sync] sched_setaffinity(cpu %d) failed: %s\n", coord_cpu_, strerror(errno));
      }
    }
    pthread_setname_np(pthread_self(), "kt_flag_coord");
    int64_t last = now_ns();
    uint32_t polls = 0;
    while (!stop_.load(std::memory_order_acquire)) {
      const uint32_t v = __atomic_load_n(ready_, __ATOMIC_ACQUIRE);
      if (v == 0) {
        // read the clock every 256 polls only (~a few us at pause cadence)
        if ((++polls & 255u) == 0 && now_ns() - last > spin_ns_) {
          struct timespec ts{0, (long)sleep_ns_};
          nanosleep(&ts, nullptr);
        } else {
          cpu_relax();
        }
        continue;
      }
      __atomic_store_n(ready_, 0u, __ATOMIC_RELAXED);  // before done: the GPU rings again only after done
      busy_site_.store(v, std::memory_order_relaxed);
      busy_since_.store(now_ns(), std::memory_order_release);
      serve_(v);
      busy_since_.store(0, std::memory_order_release);
      __atomic_store_n(done_, v, __ATOMIC_RELEASE);
      served_.fetch_add(1, std::memory_order_relaxed);
      last = now_ns();
      polls = 0;
    }
  }

  void watchdog_loop_() {
    pthread_setname_np(pthread_self(), "kt_flag_wdog");
    uint32_t seen_ready = 0;
    uint64_t seen_served = 0;
    int64_t ready_since = 0;
    while (!stop_.load(std::memory_order_acquire)) {
      struct timespec ts{0, 50000000L};
      nanosleep(&ts, nullptr);
      const int64_t now = now_ns();
      const int64_t b = busy_since_.load(std::memory_order_acquire);
      if (b != 0 && now - b > timeout_ns_) {               // one site running too long
        const uint32_t v = busy_site_.load(std::memory_order_relaxed);
        fail_("watchdog: site " + std::to_string(v) + " running > timeout; done written to unblock the GPU");
        __atomic_store_n(done_, v, __ATOMIC_RELEASE);
        busy_since_.store(now, std::memory_order_release);  // report again only after another timeout
        continue;
      }
      const uint32_t r = __atomic_load_n(ready_, __ATOMIC_ACQUIRE);  // doorbell nobody picks up
      const uint64_t sv = served_.load(std::memory_order_relaxed);
      if (r == 0 || r != seen_ready || sv != seen_served) {
        seen_ready = r;
        seen_served = sv;
        ready_since = now;
      } else if (now - ready_since > timeout_ns_) {
        fail_("watchdog: doorbell " + std::to_string(r) + " unanswered > timeout; done written to unblock the GPU");
        __atomic_store_n(ready_, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(done_, r, __ATOMIC_RELEASE);
        seen_ready = 0;
      }
    }
  }

  void serve_(uint32_t v) {
    // Always answer the doorbell: a missing done would hang the GPU stream. A failure is counted, kept for
    // take_last_error(), and printed; the partial it should have produced is then undefined.
    if (v > count_.load(std::memory_order_acquire)) {
      fail_("doorbell names unknown site " + std::to_string(v));
      return;
    }
    try {
      runner_(sites_[v - 1]);
    } catch (const std::exception& e) {
      fail_(std::string("site ") + std::to_string(v) + ": " + e.what());
    } catch (...) {
      fail_(std::string("site ") + std::to_string(v) + ": unknown exception");
    }
  }

  void fail_(const std::string& msg) {
    errors_.fetch_add(1, std::memory_order_relaxed);
    fprintf(stderr, "[kt flag_sync] ERROR %s\n", msg.c_str());
    std::lock_guard<std::mutex> g(err_mu_);
    if (last_error_.empty()) last_error_ = msg;
  }

  void check_site_(uint32_t site) const {
    if (site == 0 || site > count_.load(std::memory_order_acquire)) {
      throw std::runtime_error("flag_sync: site " + std::to_string(site) + " is not registered");
    }
  }
  void require_device_() const {
    if (!running()) throw std::runtime_error("flag_sync: not started");
    if (!device_flags_) throw std::runtime_error("flag_sync: started with device_flags=false (host-only)");
  }
  static void check_cu_(int rc, const char* what) {
    if (rc != 0) throw std::runtime_error(std::string("flag_sync: ") + what + " failed, CUresult " + std::to_string(rc));
  }

  void alloc_words_(bool device_flags) {
    device_flags_ = device_flags;
    const size_t bytes = 2 * kWordStride * sizeof(uint32_t);
    if (device_flags) {
      auto& d = Driver::get();
      if (!d.ok()) throw std::runtime_error("flag_sync: libcuda stream memop entry points not found");
      void* p = nullptr;
      // needs a current CUDA context on the calling thread (torch has made the primary context current)
      check_cu_(d.mem_host_alloc(&p, bytes, Driver::kMemHostAllocPortable | Driver::kMemHostAllocDeviceMap),
                "cuMemHostAlloc");
      std::memset(p, 0, bytes);
      words_ = (uint32_t*)p;
      unsigned long long dp = 0;
      check_cu_(d.mem_host_get_device_pointer(&dp, p, 0), "cuMemHostGetDevicePointer");
      ready_dev_ = dp;
      done_dev_ = dp + kWordStride * sizeof(uint32_t);
    } else {
      words_ = (uint32_t*)std::aligned_alloc(64, bytes);
      if (!words_) throw std::runtime_error("flag_sync: aligned_alloc failed");
      std::memset(words_, 0, bytes);
      ready_dev_ = done_dev_ = 0;
    }
    ready_ = words_;
    done_ = words_ + kWordStride;
  }
  void free_words_() {
    if (!words_) return;
    if (leak_words_) {
      words_ = ready_ = done_ = nullptr;
      leak_words_ = false;
      return;
    }
    if (device_flags_) {
      Driver::get().mem_free_host(words_);
    } else {
      std::free(words_);
    }
    words_ = ready_ = done_ = nullptr;
  }

  std::unique_ptr<Site[]> sites_;
  size_t capacity_ = 0;
  std::atomic<size_t> count_{0};
  std::mutex reg_mu_;

  uint32_t* words_ = nullptr;
  uint32_t* ready_ = nullptr;
  uint32_t* done_ = nullptr;
  unsigned long long ready_dev_ = 0;
  unsigned long long done_dev_ = 0;
  bool device_flags_ = false;
  bool leak_words_ = false;
  uint32_t probe_site_ = 0;

  int coord_cpu_ = -1;
  int64_t spin_ns_ = 0;
  int64_t sleep_ns_ = 50000;
  Runner runner_;
  std::thread thread_;
  std::thread watchdog_;
  int64_t timeout_ns_ = 0;
  std::atomic<int64_t> busy_since_{0};
  std::atomic<uint32_t> busy_site_{0};
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> served_{0};
  std::atomic<uint64_t> errors_{0};
  std::mutex err_mu_;
  std::string last_error_;
};

}  // namespace prism_flag

#endif
