#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/ip.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "onnxruntime_cxx_api.h"

namespace rbm {

constexpr uint32_t kMagic = 0x314D4252u;  // "RBM1"
constexpr uint32_t kFlagResetState = 1u << 0;
constexpr uint32_t kFlagLz4 = 1u << 1;
constexpr uint32_t kFlagPingOnly = 1u << 2;

constexpr uint32_t kCapLz4 = kFlagLz4;

constexpr uint32_t kStatusOk = 0;
constexpr uint32_t kStatusPong = 1;
constexpr uint32_t kStatusNonFinite = 2;
constexpr uint32_t kStatusRuntimeErr = 3;

constexpr size_t kNewImgBytes = 2 * 6 * 128 * 256;       // 393,216 bytes
constexpr size_t kCamFrameBytes = 6 * 128 * 256;         // 196,608 bytes per camera
constexpr size_t kCat2ImgBytes = 24 * 128 * 256;         // 786,432 bytes ([road(t-4), road(t), wide(t-4), wide(t)])
constexpr size_t kStateImgBytes = 2 * 5 * 6 * 128 * 256; // 1,966,080 bytes
constexpr size_t kStateDesireElems = 132 * 1 * 8;
constexpr size_t kStateFeatElems = 128 * 1 * 16384;
constexpr size_t kHiddenOffset = 2066;                   // outputs[2066:18450] == hidden_state (16,384 floats)
constexpr size_t kHiddenElems = 16384;
constexpr size_t kFullOutputElems = 18452;
constexpr uint32_t kWireOutputFloats = 2066;              // slices 0:2066 (all driving outputs, skips hidden_state)

inline uint16_t f32_to_f16_fast(float f) {
#if defined(__aarch64__)
  __fp16 h = static_cast<__fp16>(f);
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
#else
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
#endif
}

#pragma pack(push, 1)
struct ReqHeader {
  uint32_t magic;
  uint32_t seq;
  uint32_t flags;
  uint32_t img_bytes;
  float desire[8];
  float traffic_conv[2];
  float action_t[2];
};

struct RespHeader {
  uint32_t magic;
  uint32_t seq;
  uint32_t status;
  uint32_t out_floats;
  float infer_ms;
  float recv_ms;
};
#pragma pack(pop)

static_assert(sizeof(ReqHeader) == 64, "ReqHeader must be 64 bytes");
static_assert(sizeof(RespHeader) == 24, "RespHeader must be 24 bytes");

inline double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// Bounds-checked raw LZ4 block decoder matching LZ4_compress_fast / LZ4_compress_default.
inline int lz4_decompress_safe(const uint8_t* src, uint8_t* dst, int src_size, int max_dst_size) {
  if (src_size < 0 || max_dst_size < 0) return -1;
  const uint8_t* ip = src;
  const uint8_t* const iend = src + src_size;
  uint8_t* op = dst;
  uint8_t* const oend = dst + max_dst_size;

  while (ip < iend) {
    const uint8_t token = *ip++;
    size_t lit_len = static_cast<size_t>(token >> 4);
    if (lit_len == 15u) {
      uint8_t s;
      do {
        if (ip >= iend) return -1;
        s = *ip++;
        lit_len += s;
      } while (s == 255u);
    }
    if (lit_len > static_cast<size_t>(iend - ip) || lit_len > static_cast<size_t>(oend - op)) {
      return -1;
    }
    if (lit_len > 0u) {
      std::memcpy(op, ip, lit_len);
      ip += lit_len;
      op += lit_len;
    }
    if (ip >= iend) break;

    if (static_cast<size_t>(iend - ip) < 2u) return -1;
    const size_t offset = static_cast<size_t>(ip[0]) | (static_cast<size_t>(ip[1]) << 8);
    ip += 2;
    if (offset == 0u || offset > static_cast<size_t>(op - dst)) return -1;

    size_t match_len = static_cast<size_t>(token & 0x0Fu) + 4u;
    if ((token & 0x0Fu) == 15u) {
      uint8_t s;
      do {
        if (ip >= iend) return -1;
        s = *ip++;
        match_len += s;
      } while (s == 255u);
    }
    if (match_len > static_cast<size_t>(oend - op)) return -1;

    const uint8_t* match = op - offset;
    if (offset >= match_len) {
      std::memcpy(op, match, match_len);
      op += match_len;
    } else if (offset == 1u) {
      std::memset(op, *match, match_len);
      op += match_len;
    } else if (offset >= 8u) {
      size_t rem = match_len;
      while (rem >= 8u) {
        std::memcpy(op, match, 8u);
        op += 8u;
        match += 8u;
        rem -= 8u;
      }
      while (rem-- > 0u) {
        *op++ = *match++;
      }
    } else {
      for (size_t i = 0; i < match_len; ++i) {
        *op++ = *match++;
      }
    }
  }
  return static_cast<int>(op - dst);
}

struct ServerStats {
  uint64_t frames = 0;
  float last_infer_ms = 0.0f;
  float last_recv_ms = 0.0f;
  float avg_infer_ms = 0.0f;
  float avg_recv_ms = 0.0f;
  float max_infer_10s_ms = 0.0f;
  float max_recv_10s_ms = 0.0f;
  float max_gap_10s_ms = 0.0f;
  float fps = 0.0f;
  float link_mbps = 0.0f;
  uint64_t total_drops = 0;
  uint32_t recent_drops_10s = 0;
  uint32_t reconnects = 0;
  uint32_t recent_reconnects_60s = 0;
  uint32_t non_finite_errs = 0;
  double last_frame_ts_ms = 0.0;
  float load_ms = 0.0f;
  bool client_connected = false;
  bool using_shm = false;
  bool running = false;
};

class BigModelEngine {
 public:
  bool init(const std::string& model_path, const std::string& qnn_lib_dir,
            const std::string& ctx_cache_path, std::string* err_out = nullptr) {
    try {
      const double t0 = now_ms();
      auto slash = model_path.find_last_of('/');
      if (slash != std::string::npos && slash > 0) {
        std::string parent_dir = model_path.substr(0, slash);
        (void)chdir(parent_dir.c_str());
      }
      env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "rbm_server");
      Ort::SessionOptions opts;
      opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
      // Avoid multi-thread ORT CPU spin-wait (which drove 200%+ CPU on HTP graphs
      // and triggered Samsung SDHMS background throttling into cpuset:/abnormal).
      opts.SetIntraOpNumThreads(1);
      opts.SetInterOpNumThreads(1);
      opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
      opts.AddConfigEntry("session.inter_op.allow_spinning", "0");

      const std::string htp_so = qnn_lib_dir.empty() ? "./libQnnHtp.so" : (qnn_lib_dir + "/libQnnHtp.so");
      std::unordered_map<std::string, std::string> qnn_opts = {
        {"backend_path", htp_so},
        {"htp_performance_mode", "burst"},
        {"rpc_control_latency", "10"},
        {"htp_graph_finalization_optimization_mode", "3"},
        {"enable_htp_fp16_precision", "1"},
        {"vtcm_mb", "8"},
        {"extended_udma", "1"},
        {"enable_htp_shared_memory_allocator", "1"},
        {"qnn_context_priority", "high"},
      };
      if (!ctx_cache_path.empty()) {
        opts.AddConfigEntry("ep.context_enable", "1");
        opts.AddConfigEntry("ep.context_embed_mode", "0");
        opts.AddConfigEntry("ep.context_file_path", ctx_cache_path.c_str());
      }
      opts.AppendExecutionProvider("QNN", qnn_opts);

      session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), opts);
      load_ms_ = static_cast<float>(now_ms() - t0);

      // Auto-detect single-subgraph fast ring-buffer contexts vs legacy 7-input contexts.
      std::unordered_set<std::string> in_names;
      const size_t n_in = session_->GetInputCount();
      for (size_t i = 0; i < n_in; ++i) {
        in_names.insert(session_->GetInputNameAllocated(i, def_alloc_).get());
      }
      fast_ring_mode_ = (in_names.count("cat_2") && in_names.count("_to_copy") &&
                         in_names.count("_to_copy_1") && in_names.count("traffic_convention") &&
                         in_names.count("action_t"));

      try {
        shm_mem_ = std::make_unique<Ort::MemoryInfo>("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
        shm_alloc_ = std::make_unique<Ort::Allocator>(*session_, *shm_mem_);
        using_shm_ = true;
      } catch (const Ort::Exception&) {
        shm_alloc_.reset();
        using_shm_ = false;
      }

      OrtAllocator* alloc = using_shm_ ? static_cast<OrtAllocator*>(*shm_alloc_)
                                       : static_cast<OrtAllocator*>(def_alloc_);

      auto make_u8 = [&](const std::vector<int64_t>& sh) {
        return Ort::Value::CreateTensor<uint8_t>(alloc, sh.data(), sh.size());
      };
      auto make_f16 = [&](const std::vector<int64_t>& sh) {
        return Ort::Value::CreateTensor<Ort::Float16_t>(alloc, sh.data(), sh.size());
      };
      auto make_f32 = [&](const std::vector<int64_t>& sh) {
        return Ort::Value::CreateTensor<float>(alloc, sh.data(), sh.size());
      };

      tc_t_ = make_f32({1, 2});
      action_t_ = make_f32({1, 2});
      outputs_t_ = make_f32({1, static_cast<int64_t>(kFullOutputElems)});

      if (fast_ring_mode_) {
        cat_2_t_ = make_u8({1, 24, 128, 256});
        des_f16_t_ = make_f16({1, 33, 8});
        feat_f16_t_ = make_f16({1, 32, 32, 512});

        new_img_stage_.assign(kNewImgBytes, 0);
        desire_stage_.assign(8, 0.0f);
        img_ring_.assign(5 * kNewImgBytes, 0);
        des_ring_.assign(132 * 8, 0.0f);
        feat_ring_.assign(128 * kHiddenElems, 0);

        bindings_[0] = std::make_unique<Ort::IoBinding>(*session_);
        bindings_[0]->BindInput("cat_2", cat_2_t_);
        bindings_[0]->BindInput("_to_copy", des_f16_t_);
        bindings_[0]->BindInput("_to_copy_1", feat_f16_t_);
        bindings_[0]->BindInput("traffic_convention", tc_t_);
        bindings_[0]->BindInput("action_t", action_t_);
        bindings_[0]->BindOutput("outputs", outputs_t_);
      } else {
        new_img_t_ = make_u8({2, 6, 128, 256});
        desire_t_ = make_f32({8});
        state_img_t_[0] = make_u8({2, 5, 6, 128, 256});
        state_img_t_[1] = make_u8({2, 5, 6, 128, 256});
        state_desire_t_[0] = make_f32({132, 1, 8});
        state_desire_t_[1] = make_f32({132, 1, 8});
        state_feat_t_[0] = make_f32({128, 1, 16384});
        state_feat_t_[1] = make_f32({128, 1, 16384});

        for (int c = 0; c < 2; ++c) {
          int n = c ^ 1;
          bindings_[c] = std::make_unique<Ort::IoBinding>(*session_);
          bindings_[c]->BindInput("new_img", new_img_t_);
          bindings_[c]->BindInput("desire", desire_t_);
          bindings_[c]->BindInput("traffic_convention", tc_t_);
          bindings_[c]->BindInput("action_t", action_t_);
          bindings_[c]->BindInput("state_img_q", state_img_t_[c]);
          bindings_[c]->BindInput("state_desire_q", state_desire_t_[c]);
          bindings_[c]->BindInput("state_feat_q", state_feat_t_[c]);
          bindings_[c]->BindOutput("outputs", outputs_t_);
          bindings_[c]->BindOutput("next_state_img_q", state_img_t_[n]);
          bindings_[c]->BindOutput("next_state_desire_q", state_desire_t_[n]);
          bindings_[c]->BindOutput("next_state_feat_q", state_feat_t_[n]);
        }
      }

      reset_state();
      // Warm up HTP clocks and FastRPC mappings once.
      std::memset(new_img_ptr(), 128, kNewImgBytes);
      std::memset(desire_ptr(), 0, 8 * sizeof(float));
      tc_ptr()[0] = 1.0f;
      tc_ptr()[1] = 0.0f;
      action_t_ptr()[0] = 0.0f;
      action_t_ptr()[1] = 0.0f;
      for (int i = 0; i < 3; ++i) {
        (void)run_step(nullptr);
      }
      reset_state();
      return true;
    } catch (const std::exception& e) {
      if (err_out) *err_out = e.what();
      return false;
    }
  }

  void reset_state() {
    if (fast_ring_mode_) {
      std::memset(img_ring_.data(), 0, img_ring_.size());
      std::memset(des_ring_.data(), 0, des_ring_.size() * sizeof(float));
      std::memset(feat_ring_.data(), 0, feat_ring_.size() * sizeof(uint16_t));
      img_head_ = 0;
      des_head_ = 0;
      feat_head_ = 0;
    } else {
      for (int i = 0; i < 2; ++i) {
        std::memset(state_img_t_[i].GetTensorMutableData<uint8_t>(), 0, kStateImgBytes);
        std::memset(state_desire_t_[i].GetTensorMutableData<float>(), 0, kStateDesireElems * sizeof(float));
        std::memset(state_feat_t_[i].GetTensorMutableData<float>(), 0, kStateFeatElems * sizeof(float));
      }
      cur_ = 0;
    }
  }

  uint8_t* new_img_ptr() {
    return fast_ring_mode_ ? new_img_stage_.data() : new_img_t_.GetTensorMutableData<uint8_t>();
  }
  float* desire_ptr() {
    return fast_ring_mode_ ? desire_stage_.data() : desire_t_.GetTensorMutableData<float>();
  }
  float* tc_ptr() { return tc_t_.GetTensorMutableData<float>(); }
  float* action_t_ptr() { return action_t_.GetTensorMutableData<float>(); }
  const float* outputs_ptr() const { return outputs_t_.GetTensorData<float>(); }

  bool run_step(float* infer_ms_out) {
    const double t0 = now_ms();
    if (fast_ring_mode_) {
      // 1. Image ring buffer: append new_img [road, wide] and pack cat_2 = [road(t-4), road(t), wide(t-4), wide(t)].
      const int cur = img_head_;
      const int prev4 = (cur + 1) % 5;
      uint8_t* dst_slot = img_ring_.data() + static_cast<size_t>(cur) * kNewImgBytes;
      const uint8_t* prev_slot = img_ring_.data() + static_cast<size_t>(prev4) * kNewImgBytes;
      std::memcpy(dst_slot, new_img_stage_.data(), kNewImgBytes);
      uint8_t* cat2 = cat_2_t_.GetTensorMutableData<uint8_t>();
      std::memcpy(cat2 + 0 * kCamFrameBytes, prev_slot + 0 * kCamFrameBytes, kCamFrameBytes);
      std::memcpy(cat2 + 1 * kCamFrameBytes, dst_slot  + 0 * kCamFrameBytes, kCamFrameBytes);
      std::memcpy(cat2 + 2 * kCamFrameBytes, prev_slot + 1 * kCamFrameBytes, kCamFrameBytes);
      std::memcpy(cat2 + 3 * kCamFrameBytes, dst_slot  + 1 * kCamFrameBytes, kCamFrameBytes);
      img_head_ = prev4;

      // 2. Desire ring buffer: append desire[8], max-pool every 4 frames -> _to_copy [1, 33, 8] FP16.
      std::memcpy(des_ring_.data() + static_cast<size_t>(des_head_) * 8, desire_stage_.data(), 8 * sizeof(float));
      des_head_ = (des_head_ + 1) % 132;
      auto* des_out = des_f16_t_.GetTensorMutableData<Ort::Float16_t>();
      for (int g = 0; g < 33; ++g) {
        const float* p0 = des_ring_.data() + static_cast<size_t>((des_head_ + g * 4 + 0) % 132) * 8;
        const float* p1 = des_ring_.data() + static_cast<size_t>((des_head_ + g * 4 + 1) % 132) * 8;
        const float* p2 = des_ring_.data() + static_cast<size_t>((des_head_ + g * 4 + 2) % 132) * 8;
        const float* p3 = des_ring_.data() + static_cast<size_t>((des_head_ + g * 4 + 3) % 132) * 8;
        for (int c = 0; c < 8; ++c) {
          float m = std::max(std::max(p0[c], p1[c]), std::max(p2[c], p3[c]));
          des_out[g * 8 + c].val = f32_to_f16_fast(m);
        }
      }

      // 3. Feature ring buffer: gather every 4th slot (32 x 32KB = 1 MB) -> _to_copy_1 [1, 32, 32, 512] FP16.
      auto* feat_out = feat_f16_t_.GetTensorMutableData<Ort::Float16_t>();
      for (int j = 0; j < 32; ++j) {
        const int slot = (feat_head_ + j * 4) & 127;
        std::memcpy(feat_out + static_cast<size_t>(j) * kHiddenElems,
                    feat_ring_.data() + static_cast<size_t>(slot) * kHiddenElems,
                    kHiddenElems * sizeof(uint16_t));
      }

      // 4. Single fused HTP EPContext call!
      session_->Run(run_opts_, *bindings_[0]);

      // 5. Append outputs[2066:18450] (hidden_state) as FP16 into feature ring buffer.
      const float* hid = outputs_ptr() + kHiddenOffset;
      uint16_t* dst_feat = feat_ring_.data() + static_cast<size_t>(feat_head_) * kHiddenElems;
      for (size_t i = 0; i < kHiddenElems; ++i) {
        dst_feat[i] = f32_to_f16_fast(hid[i]);
      }
      feat_head_ = (feat_head_ + 1) & 127;
    } else {
      session_->Run(run_opts_, *bindings_[cur_]);
      cur_ ^= 1;
    }
    const float dt = static_cast<float>(now_ms() - t0);
    if (infer_ms_out) *infer_ms_out = dt;
    const float* out = outputs_ptr();
    for (uint32_t i = 0; i < kWireOutputFloats; ++i) {
      if (!std::isfinite(out[i])) return false;
    }
    return true;
  }

  float load_ms() const { return load_ms_; }
  bool using_shm() const { return using_shm_; }
  bool fast_ring_mode() const { return fast_ring_mode_; }

 private:
  std::unique_ptr<Ort::Env> env_;
  std::unique_ptr<Ort::Session> session_;
  std::unique_ptr<Ort::MemoryInfo> shm_mem_;
  std::unique_ptr<Ort::Allocator> shm_alloc_;
  Ort::AllocatorWithDefaultOptions def_alloc_;
  Ort::RunOptions run_opts_;

  Ort::Value new_img_t_{nullptr};
  Ort::Value desire_t_{nullptr};
  Ort::Value tc_t_{nullptr};
  Ort::Value action_t_{nullptr};
  Ort::Value state_img_t_[2] = {Ort::Value{nullptr}, Ort::Value{nullptr}};
  Ort::Value state_desire_t_[2] = {Ort::Value{nullptr}, Ort::Value{nullptr}};
  Ort::Value state_feat_t_[2] = {Ort::Value{nullptr}, Ort::Value{nullptr}};
  Ort::Value cat_2_t_{nullptr};
  Ort::Value des_f16_t_{nullptr};
  Ort::Value feat_f16_t_{nullptr};
  Ort::Value outputs_t_{nullptr};
  std::unique_ptr<Ort::IoBinding> bindings_[2];

  // Cached-DRAM staging & ring buffers for single-subgraph fast mode.
  std::vector<uint8_t> new_img_stage_;
  std::vector<float> desire_stage_;
  std::vector<uint8_t> img_ring_;
  std::vector<float> des_ring_;
  std::vector<uint16_t> feat_ring_;
  int img_head_ = 0;
  int des_head_ = 0;
  int feat_head_ = 0;
  bool fast_ring_mode_ = false;

  int cur_ = 0;
  float load_ms_ = 0.0f;
  bool using_shm_ = false;
};

inline bool read_exact(int fd, void* dst, size_t n) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t got = 0;
  while (got < n) {
    ssize_t r = recv(fd, p + got, n - got, 0);
    if (r <= 0) return false;
    got += static_cast<size_t>(r);
  }
  return true;
}

inline bool write_exact(int fd, const void* src, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(src);
  size_t sent = 0;
  while (sent < n) {
    ssize_t w = send(fd, p + sent, n - sent, MSG_NOSIGNAL);
    if (w <= 0) return false;
    sent += static_cast<size_t>(w);
  }
  return true;
}

inline void configure_socket(int fd) {
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
  setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
  int tos = IPTOS_LOWDELAY;
  setsockopt(fd, IPPROTO_IP, IP_TOS, &tos, sizeof(tos));
  int buf_sz = 1024 * 1024;
  setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
  setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
}

class TcpServer {
 public:
  static int open_listen_socket(int port) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) return -1;
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 || listen(srv, 2) < 0) {
      close(srv);
      return -1;
    }

    struct timeval tv{};
    tv.tv_sec = 0;
    tv.tv_usec = 250000;
    setsockopt(srv, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    return srv;
  }

  bool start(BigModelEngine* engine, int port, std::atomic<bool>* stop_flag,
             std::mutex* stats_mu = nullptr, ServerStats* stats = nullptr, bool log_stdout = true) {
    int srv = open_listen_socket(port);
    if (srv < 0) return false;
    return serve_bound(srv, engine, port, stop_flag, stats_mu, stats, log_stdout);
  }

  bool serve_bound(int srv, BigModelEngine* engine, int port, std::atomic<bool>* stop_flag,
                   std::mutex* stats_mu = nullptr, ServerStats* stats = nullptr, bool log_stdout = true) {

    if (stats_mu && stats) {
      std::lock_guard<std::mutex> lk(*stats_mu);
      stats->running = true;
      stats->load_ms = engine->load_ms();
      stats->using_shm = engine->using_shm();
    }
    if (log_stdout) {
      std::printf("RBM1 server listening on 0.0.0.0:%d (load=%.1fms, shm=%d)\n",
                  port, engine->load_ms(), engine->using_shm() ? 1 : 0);
      std::fflush(stdout);
    }

    struct FrameSample {
      double ts_ms;
      float recv_ms;
      float infer_ms;
      float gap_ms;
      uint32_t dropped;
    };
    uint32_t data_sessions = 0;
    std::deque<double> reconnect_times_ms;

    while (!stop_flag->load()) {
      sockaddr_in cli_addr{};
      socklen_t cli_len = sizeof(cli_addr);
      int cli = accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
      if (cli < 0) continue;

      configure_socket(cli);
      struct timeval ctv{};
      ctv.tv_sec = 10;
      ctv.tv_usec = 0;
      setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &ctv, sizeof(ctv));

      char ip_str[INET_ADDRSTRLEN] = {};
      inet_ntop(AF_INET, &cli_addr.sin_addr, ip_str, sizeof(ip_str));
      if (log_stdout) {
        std::printf("Client connected from %s:%d\n", ip_str, ntohs(cli_addr.sin_port));
        std::fflush(stdout);
      }

      engine->reset_state();
      double ema_infer = 0.0;
      double ema_recv = 0.0;
      double prev_frame_ms = 0.0;
      uint64_t sess_frames = 0;
      std::deque<FrameSample> win10s;
      std::vector<uint8_t> lz4_in(kNewImgBytes);
      // Decode into L2-cached DRAM before copying to QnnHtpShared so match back-references stay fast.
      std::vector<uint8_t> lz4_out(kNewImgBytes);
      std::vector<uint8_t> resp_tx(sizeof(RespHeader) + kWireOutputFloats * sizeof(float));

      while (!stop_flag->load()) {
        ReqHeader req{};
        if (!read_exact(cli, &req, sizeof(req))) break;
        if (req.magic != kMagic) break;

        if (req.flags & kFlagPingOnly) {
          RespHeader resp{kMagic, req.seq, kStatusPong, kCapLz4, 0.0f, 0.0f};
          if (!write_exact(cli, &resp, sizeof(resp))) break;
          continue;
        }

        const double t_frame_ms = now_ms();
        const double t_rx0 = t_frame_ms;
        if (req.flags & kFlagLz4) {
          if (req.img_bytes == 0 || req.img_bytes > kNewImgBytes) break;
          if (!read_exact(cli, lz4_in.data(), req.img_bytes)) break;
          const int dec = lz4_decompress_safe(
              lz4_in.data(), lz4_out.data(),
              static_cast<int>(req.img_bytes), static_cast<int>(kNewImgBytes));
          if (dec != static_cast<int>(kNewImgBytes)) break;
          std::memcpy(engine->new_img_ptr(), lz4_out.data(), kNewImgBytes);
        } else {
          if (req.img_bytes != kNewImgBytes) break;
          if (!read_exact(cli, engine->new_img_ptr(), kNewImgBytes)) break;
        }
        const float recv_ms = static_cast<float>(now_ms() - t_rx0);
#ifdef TCP_QUICKACK
        int qa = 1;
        setsockopt(cli, IPPROTO_TCP, TCP_QUICKACK, &qa, sizeof(qa));
#endif
        if (req.flags & kFlagResetState) {
          engine->reset_state();
        }
        std::memcpy(engine->desire_ptr(), req.desire, sizeof(req.desire));
        std::memcpy(engine->tc_ptr(), req.traffic_conv, sizeof(req.traffic_conv));
        std::memcpy(engine->action_t_ptr(), req.action_t, sizeof(req.action_t));

        float infer_ms = 0.0f;
        bool ok = false;
        try {
          ok = engine->run_step(&infer_ms);
        } catch (const std::exception&) {
          ok = false;
        }

        RespHeader resp{};
        resp.magic = kMagic;
        resp.seq = req.seq;
        resp.status = ok ? kStatusOk : kStatusNonFinite;
        resp.out_floats = ok ? kWireOutputFloats : 0;
        resp.infer_ms = infer_ms;
        resp.recv_ms = recv_ms;

        std::memcpy(resp_tx.data(), &resp, sizeof(resp));
        size_t tx_bytes = sizeof(resp);
        if (ok) {
          const size_t out_bytes = kWireOutputFloats * sizeof(float);
          std::memcpy(resp_tx.data() + sizeof(resp), engine->outputs_ptr(), out_bytes);
          tx_bytes += out_bytes;
        }
        if (!write_exact(cli, resp_tx.data(), tx_bytes)) break;

        ++sess_frames;
        if (sess_frames == 1) {
          ++data_sessions;
          if (data_sessions > 1) {
            reconnect_times_ms.push_back(t_frame_ms);
          }
        }
        while (!reconnect_times_ms.empty() && (t_frame_ms - reconnect_times_ms.front()) > 60000.0) {
          reconnect_times_ms.pop_front();
        }

        float gap_ms = 0.0f;
        uint32_t dropped = 0;
        if (sess_frames > 1 && prev_frame_ms > 0.0 && !(req.flags & kFlagResetState)) {
          gap_ms = static_cast<float>(t_frame_ms - prev_frame_ms);
          if (gap_ms > 85.0f) {
            long missed = std::lround(gap_ms / 50.0) - 1L;
            dropped = static_cast<uint32_t>(missed > 1L ? missed : 1L);
          }
        }
        prev_frame_ms = t_frame_ms;

        win10s.push_back(FrameSample{t_frame_ms, recv_ms, infer_ms, gap_ms, dropped});
        while (!win10s.empty() && (t_frame_ms - win10s.front().ts_ms) > 10000.0) {
          win10s.pop_front();
        }

        float max_rx_10s = 0.0f;
        float max_inf_10s = 0.0f;
        float max_gap_10s = 0.0f;
        uint32_t drops_10s = 0;
        double fps_first_ts = -1.0;
        uint32_t fps_cnt = 0;
        for (const auto& smp : win10s) {
          if (smp.recv_ms > max_rx_10s) max_rx_10s = smp.recv_ms;
          if (smp.infer_ms > max_inf_10s) max_inf_10s = smp.infer_ms;
          if (smp.gap_ms > max_gap_10s) max_gap_10s = smp.gap_ms;
          drops_10s += smp.dropped;
          if ((t_frame_ms - smp.ts_ms) <= 2000.0) {
            if (fps_first_ts < 0.0) fps_first_ts = smp.ts_ms;
            ++fps_cnt;
          }
        }
        float rolling_fps = 0.0f;
        if (fps_cnt >= 2 && (t_frame_ms - fps_first_ts) >= 200.0) {
          rolling_fps = static_cast<float>((static_cast<double>(fps_cnt - 1u) * 1000.0) / (t_frame_ms - fps_first_ts));
        }

        ema_infer = (sess_frames == 1) ? infer_ms : (0.95 * ema_infer + 0.05 * infer_ms);
        ema_recv = (sess_frames == 1) ? recv_ms : (0.90 * ema_recv + 0.10 * recv_ms);
        const float link_mbps = (ema_recv > 0.05)
            ? static_cast<float>((static_cast<double>(req.img_bytes) * 8.0) / (ema_recv * 1000.0))
            : 0.0f;

        if (stats_mu && stats) {
          std::lock_guard<std::mutex> lk(*stats_mu);
          stats->client_connected = true;
          stats->frames++;
          stats->last_infer_ms = infer_ms;
          stats->last_recv_ms = recv_ms;
          stats->avg_infer_ms = static_cast<float>(ema_infer);
          stats->avg_recv_ms = static_cast<float>(ema_recv);
          stats->max_infer_10s_ms = max_inf_10s;
          stats->max_recv_10s_ms = max_rx_10s;
          stats->max_gap_10s_ms = max_gap_10s;
          stats->fps = rolling_fps;
          stats->link_mbps = link_mbps;
          stats->total_drops += dropped;
          stats->recent_drops_10s = drops_10s;
          stats->reconnects = (data_sessions > 1) ? (data_sessions - 1u) : 0u;
          stats->recent_reconnects_60s = static_cast<uint32_t>(reconnect_times_ms.size());
          if (!ok) stats->non_finite_errs++;
          stats->last_frame_ts_ms = t_frame_ms;
        }
        if (log_stdout && (sess_frames % 100 == 0 || sess_frames == 1)) {
          std::printf("  frame #%llu: fps=%.2f recv=%.2fms infer=%.2fms (ema=%.2fms) drops10=%u\n",
                      static_cast<unsigned long long>(sess_frames), rolling_fps, recv_ms, infer_ms, ema_infer, drops_10s);
          std::fflush(stdout);
        }
      }

      close(cli);
      if (log_stdout) {
        std::printf("Client disconnected after %llu frames\n", static_cast<unsigned long long>(sess_frames));
        std::fflush(stdout);
      }
      if (stats_mu && stats) {
        std::lock_guard<std::mutex> lk(*stats_mu);
        stats->client_connected = false;
        stats->fps = 0.0f;
        stats->max_infer_10s_ms = 0.0f;
        stats->max_recv_10s_ms = 0.0f;
        stats->max_gap_10s_ms = 0.0f;
        stats->recent_drops_10s = 0;
        stats->last_frame_ts_ms = 0.0;
      }
    }

    close(srv);
    if (stats_mu && stats) {
      std::lock_guard<std::mutex> lk(*stats_mu);
      stats->running = false;
      stats->client_connected = false;
    }
    return true;
  }
};

}  // namespace rbm
