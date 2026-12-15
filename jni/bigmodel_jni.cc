#include <jni.h>
#include <android/log.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "bigmodel_engine.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "BigModelHTP", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "BigModelHTP", __VA_ARGS__)

namespace {
std::mutex g_mu;
std::mutex g_stats_mu;
rbm::ServerStats g_stats;
std::string g_last_err;
std::atomic<bool> g_stop{false};
std::thread g_thread;

bool read_varint(const uint8_t* buf, size_t end, size_t& i, uint64_t& val) {
  val = 0;
  int shift = 0;
  while (i < end && shift < 64) {
    uint8_t b = buf[i++];
    val |= uint64_t(b & 0x7f) << shift;
    if (!(b & 0x80)) return true;
    shift += 7;
  }
  return false;
}

size_t varint_size(uint64_t v) {
  size_t n = 1;
  while (v >= 0x80) { v >>= 7; ++n; }
  return n;
}

void append_varint(std::vector<uint8_t>& out, uint64_t v) {
  while (true) {
    uint8_t b = v & 0x7f;
    v >>= 7;
    if (v) out.push_back(b | 0x80);
    else { out.push_back(b); return; }
  }
}

void write_varint_stream(std::ofstream& ofs, uint64_t v) {
  uint8_t buf[10];
  size_t n = 0;
  while (true) {
    uint8_t b = v & 0x7f;
    v >>= 7;
    if (v) buf[n++] = b | 0x80;
    else { buf[n++] = b; break; }
  }
  ofs.write(reinterpret_cast<const char*>(buf), n);
}

void append_bytes_field(std::vector<uint8_t>& out, uint32_t fn, const uint8_t* p, size_t n) {
  append_varint(out, (uint64_t(fn) << 3) | 2);
  append_varint(out, n);
  out.insert(out.end(), p, p + n);
}

struct PbField {
  uint32_t fn, wt;
  size_t raw_start, raw_end;
  size_t val_start, val_end;
};

bool parse_pb_fields(const uint8_t* buf, size_t start, size_t end, std::vector<PbField>& res) {
  res.clear();
  size_t i = start;
  while (i < end) {
    PbField f{};
    f.raw_start = i;
    uint64_t tag = 0;
    if (!read_varint(buf, end, i, tag)) return false;
    f.fn = uint32_t(tag >> 3);
    f.wt = uint32_t(tag & 7);
    if (f.wt == 0) {
      f.val_start = i;
      uint64_t dummy = 0;
      if (!read_varint(buf, end, i, dummy)) return false;
      f.val_end = i;
    } else if (f.wt == 1) {
      f.val_start = i;
      if (end - i < 8) return false;
      i += 8;
      f.val_end = i;
    } else if (f.wt == 2) {
      uint64_t l = 0;
      if (!read_varint(buf, end, i, l)) return false;
      f.val_start = i;
      if (l > end - i) return false;
      i += size_t(l);
      f.val_end = i;
    } else if (f.wt == 5) {
      f.val_start = i;
      if (end - i < 4) return false;
      i += 4;
      f.val_end = i;
    } else {
      return false;
    }
    f.raw_end = i;
    res.push_back(f);
  }
  return true;
}

void chdir_parent(const std::string& path) {
  auto slash = path.find_last_of('/');
  if (slash != std::string::npos && slash > 0) {
    std::string dir = path.substr(0, slash);
    (void)chdir(dir.c_str());
  }
}
}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_suburbazine_bigmodel_BigModelService_nativeCleanOnnx(
    JNIEnv* env, jclass, jstring j_raw_path, jstring j_clean_path) {
  const char* rp = env->GetStringUTFChars(j_raw_path, nullptr);
  const char* cp = env->GetStringUTFChars(j_clean_path, nullptr);
  std::string raw_path(rp ? rp : "");
  std::string clean_path(cp ? cp : "");
  env->ReleaseStringUTFChars(j_raw_path, rp);
  env->ReleaseStringUTFChars(j_clean_path, cp);

  int fd = open(raw_path.c_str(), O_RDONLY);
  if (fd < 0) return env->NewStringUTF("ERR: failed to open raw onnx");
  struct stat st{};
  if (fstat(fd, &st) != 0 || st.st_size <= 0) {
    close(fd);
    return env->NewStringUTF("ERR: raw onnx empty or unreadable");
  }
  const size_t sz = static_cast<size_t>(st.st_size);
  void* mapped = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (mapped == MAP_FAILED) {
    return env->NewStringUTF("ERR: mmap failed on raw onnx");
  }
  const uint8_t* data = static_cast<const uint8_t*>(mapped);

  std::vector<PbField> top_fields;
  if (!parse_pb_fields(data, 0, sz, top_fields)) {
    munmap(mapped, sz);
    return env->NewStringUTF("ERR: corrupt ONNX protobuf");
  }

  std::ofstream ofs(clean_path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    munmap(mapped, sz);
    return env->NewStringUTF("ERR: failed to open clean onnx output");
  }
  std::vector<char> io_buf(1024 * 1024);
  ofs.rdbuf()->pubsetbuf(io_buf.data(), io_buf.size());

  int replaced = 0, removed_opset = 0;
  std::vector<PbField> sub_fields, node_fields;

  for (const auto& f : top_fields) {
    if (f.fn == 8 && f.wt == 2) {
      // opset_import
      std::string dom;
      if (parse_pb_fields(data, f.val_start, f.val_end, sub_fields)) {
        for (const auto& of : sub_fields) {
          if (of.fn == 1 && of.wt == 2) {
            dom.assign(reinterpret_cast<const char*>(data + of.val_start), of.val_end - of.val_start);
          }
        }
      }
      if (dom == "org.tinygrad") {
        removed_opset++;
        continue;
      }
      ofs.write(reinterpret_cast<const char*>(data + f.raw_start), f.raw_end - f.raw_start);
    } else if (f.fn == 7 && f.wt == 2) {
      // GraphProto: 2-pass streaming rewrite (< 4 MB RAM instead of 2.3 GB!)
      if (!parse_pb_fields(data, f.val_start, f.val_end, sub_fields)) {
        ofs.close();
        munmap(mapped, sz);
        return env->NewStringUTF("ERR: corrupt ONNX GraphProto");
      }

      struct PatchedNode {
        size_t idx;
        std::vector<uint8_t> bytes;
      };
      std::vector<PatchedNode> patches;
      size_t new_graph_len = 0;

      for (size_t idx = 0; idx < sub_fields.size(); ++idx) {
        const auto& gf = sub_fields[idx];
        bool is_contiguous = false;
        if (gf.fn == 1 && gf.wt == 2 && parse_pb_fields(data, gf.val_start, gf.val_end, node_fields)) {
          std::string op, dom;
          for (const auto& nf : node_fields) {
            if (nf.fn == 4 && nf.wt == 2) {
              op.assign(reinterpret_cast<const char*>(data + nf.val_start), nf.val_end - nf.val_start);
            } else if (nf.fn == 7 && nf.wt == 2) {
              dom.assign(reinterpret_cast<const char*>(data + nf.val_start), nf.val_end - nf.val_start);
            }
          }
          if (dom == "org.tinygrad" && op == "Contiguous") {
            is_contiguous = true;
            std::vector<uint8_t> nn;
            for (const auto& nf : node_fields) {
              if (nf.fn == 4 && nf.wt == 2) {
                const char* id = "Identity";
                append_bytes_field(nn, 4, reinterpret_cast<const uint8_t*>(id), 8);
              } else if (nf.fn == 7 && nf.wt == 2) {
                continue;
              } else {
                nn.insert(nn.end(), data + nf.raw_start, data + nf.raw_end);
              }
            }
            std::vector<uint8_t> wrapped;
            append_bytes_field(wrapped, 1, nn.data(), nn.size());
            new_graph_len += wrapped.size();
            patches.push_back({idx, std::move(wrapped)});
            replaced++;
          }
        }
        if (!is_contiguous) {
          new_graph_len += (gf.raw_end - gf.raw_start);
        }
      }

      // Stream GraphProto header + fields directly to disk
      write_varint_stream(ofs, (uint64_t(7) << 3) | 2);
      write_varint_stream(ofs, new_graph_len);
      size_t p_cursor = 0;
      for (size_t idx = 0; idx < sub_fields.size(); ++idx) {
        if (p_cursor < patches.size() && patches[p_cursor].idx == idx) {
          const auto& pb = patches[p_cursor].bytes;
          ofs.write(reinterpret_cast<const char*>(pb.data()), pb.size());
          p_cursor++;
        } else {
          const auto& gf = sub_fields[idx];
          ofs.write(reinterpret_cast<const char*>(data + gf.raw_start), gf.raw_end - gf.raw_start);
        }
      }
    } else {
      ofs.write(reinterpret_cast<const char*>(data + f.raw_start), f.raw_end - f.raw_start);
    }
  }

  ofs.flush();
  const bool ok = static_cast<bool>(ofs);
  const auto out_sz = static_cast<size_t>(ofs.tellp());
  ofs.close();
  munmap(mapped, sz);

  if (!ok) {
    return env->NewStringUTF("ERR: failed writing cleaned onnx (low storage?)");
  }
  LOGI("Cleaned ONNX %zu -> %zu bytes (replaced=%d, removed_opset=%d)", sz, out_sz, replaced, removed_opset);
  char msg[128];
  std::snprintf(msg, sizeof(msg), "OK: replaced=%d opset=%d", replaced, removed_opset);
  return env->NewStringUTF(msg);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_suburbazine_bigmodel_BigModelService_nativeCompileHtp(
    JNIEnv* env, jclass, jstring j_clean_path, jstring j_lib_dir, jstring j_ctx_out) {
  const char* cp = env->GetStringUTFChars(j_clean_path, nullptr);
  const char* ld = env->GetStringUTFChars(j_lib_dir, nullptr);
  const char* co = env->GetStringUTFChars(j_ctx_out, nullptr);
  std::string clean_path(cp ? cp : "");
  std::string lib_dir(ld ? ld : "");
  std::string ctx_out(co ? co : "");
  env->ReleaseStringUTFChars(j_clean_path, cp);
  env->ReleaseStringUTFChars(j_lib_dir, ld);
  env->ReleaseStringUTFChars(j_ctx_out, co);

  chdir_parent(ctx_out);
  std::string adsp_path = lib_dir + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp";
  setenv("ADSP_LIBRARY_PATH", adsp_path.c_str(), 1);
  LOGI("Compiling ONNX to HTP v81 context: %s -> %s", clean_path.c_str(), ctx_out.c_str());

  try {
    const double t0 = rbm::now_ms();
    Ort::Env ort_env(ORT_LOGGING_LEVEL_WARNING, "rbm_compile");
    Ort::SessionOptions opts;
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.SetIntraOpNumThreads(4);
    opts.SetInterOpNumThreads(1);
    opts.AddConfigEntry("ep.context_enable", "1");
    opts.AddConfigEntry("ep.context_embed_mode", "0");
    opts.AddConfigEntry("ep.context_file_path", ctx_out.c_str());
    std::unordered_map<std::string, std::string> qnn_opts = {
      {"backend_path", lib_dir + "/libQnnHtp.so"},
      {"htp_performance_mode", "burst"},
      {"htp_graph_finalization_optimization_mode", "3"},
      {"enable_htp_fp16_precision", "1"},
      {"qnn_context_priority", "high"},
    };
    opts.AppendExecutionProvider("QNN", qnn_opts);
    Ort::Session session(ort_env, clean_path.c_str(), opts);
    const double secs = (rbm::now_ms() - t0) / 1000.0;
    LOGI("Compiled HTP context in %.1fs -> %s", secs, ctx_out.c_str());
    char msg[128];
    std::snprintf(msg, sizeof(msg), "OK: compiled in %.1fs", secs);
    return env->NewStringUTF(msg);
  } catch (const std::exception& e) {
    LOGE("HTP compile failed: %s", e.what());
    return env->NewStringUTF(("ERR: " + std::string(e.what())).c_str());
  }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_suburbazine_bigmodel_BigModelService_nativeStart(
    JNIEnv* env, jobject, jstring j_model_path, jstring j_lib_dir, jint j_port) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (g_thread.joinable()) {
    return env->NewStringUTF("OK: already running");
  }

  const char* mp = env->GetStringUTFChars(j_model_path, nullptr);
  const char* ld = env->GetStringUTFChars(j_lib_dir, nullptr);
  std::string model_path(mp ? mp : "");
  std::string lib_dir(ld ? ld : "");
  env->ReleaseStringUTFChars(j_model_path, mp);
  env->ReleaseStringUTFChars(j_lib_dir, ld);
  int port = static_cast<int>(j_port);

  std::string adsp_path = lib_dir + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp";
  setenv("ADSP_LIBRARY_PATH", adsp_path.c_str(), 1);
  LOGI("Starting BigModel HTP: model=%s lib_dir=%s port=%d", model_path.c_str(), lib_dir.c_str(), port);

  g_stop.store(false);
  {
    std::lock_guard<std::mutex> slk(g_stats_mu);
    g_stats = rbm::ServerStats{};
    g_last_err.clear();
  }

  auto engine = std::make_shared<rbm::BigModelEngine>();
  std::string err;
  if (!engine->init(model_path, lib_dir, "", &err)) {
    LOGE("Engine init failed: %s", err.c_str());
    std::lock_guard<std::mutex> slk(g_stats_mu);
    g_last_err = err;
    return env->NewStringUTF(("ERR: " + err).c_str());
  }

  int srv_fd = rbm::TcpServer::open_listen_socket(port);
  if (srv_fd < 0) {
    std::string berr = "Failed to bind TCP port " + std::to_string(port);
    LOGE("%s", berr.c_str());
    std::lock_guard<std::mutex> slk(g_stats_mu);
    g_last_err = berr;
    return env->NewStringUTF(("ERR: " + berr).c_str());
  }

  LOGI("Engine ready (load=%.1fms shm=%d), listening on :%d",
       engine->load_ms(), engine->using_shm() ? 1 : 0, port);

  g_thread = std::thread([engine, srv_fd, port]() {
    pthread_setname_np(pthread_self(), "rbm-htp-srv");
    (void)setpriority(PRIO_PROCESS, 0, -8);
    rbm::TcpServer srv;
    srv.serve_bound(srv_fd, engine.get(), port, &g_stop, &g_stats_mu, &g_stats, false);
    LOGI("TcpServer exited cleanly");
  });

  return env->NewStringUTF("OK");
}

extern "C" JNIEXPORT void JNICALL
Java_com_suburbazine_bigmodel_BigModelService_nativeStop(JNIEnv*, jobject) {
  std::lock_guard<std::mutex> lk(g_mu);
  g_stop.store(true);
  if (g_thread.joinable()) {
    g_thread.join();
  }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_suburbazine_bigmodel_BigModelService_nativeGetStats(JNIEnv* env, jclass) {
  rbm::ServerStats s;
  std::string err;
  {
    std::lock_guard<std::mutex> slk(g_stats_mu);
    s = g_stats;
    err = g_last_err;
  }
  char buf[512];
  std::snprintf(buf, sizeof(buf),
                "running=%d|connected=%d|frames=%llu|infer=%.2f|avg=%.2f|rx=%.2f|load=%.1f|shm=%d|err=%s",
                s.running ? 1 : 0,
                s.client_connected ? 1 : 0,
                static_cast<unsigned long long>(s.frames),
                s.last_infer_ms,
                s.avg_infer_ms,
                s.last_recv_ms,
                s.load_ms,
                s.using_shm ? 1 : 0,
                err.c_str());
  return env->NewStringUTF(buf);
}
