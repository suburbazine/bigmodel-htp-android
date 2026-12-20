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
#include <cstring>
#include <fstream>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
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

void append_str_field(std::vector<uint8_t>& out, uint32_t fn, const std::string& s) {
  append_bytes_field(out, fn, reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

void append_varint_field(std::vector<uint8_t>& out, uint32_t fn, uint64_t v) {
  append_varint(out, (uint64_t(fn) << 3) | 0);
  append_varint(out, v);
}

std::vector<uint8_t> make_tensor_proto(const std::string& name, int32_t data_type,
                                       const std::vector<int64_t>& dims,
                                       const void* raw_data, size_t raw_bytes) {
  std::vector<uint8_t> t;
  for (int64_t d : dims) append_varint_field(t, 1, static_cast<uint64_t>(d));
  append_varint_field(t, 2, static_cast<uint64_t>(data_type));
  append_str_field(t, 8, name);
  append_bytes_field(t, 9, static_cast<const uint8_t*>(raw_data), raw_bytes);
  return t;
}

std::vector<uint8_t> make_value_info_proto(const std::string& name, int32_t elem_type,
                                           const std::vector<int64_t>& dims) {
  std::vector<uint8_t> shape;
  for (int64_t d : dims) {
    std::vector<uint8_t> dim;
    append_varint_field(dim, 1, static_cast<uint64_t>(d));
    append_bytes_field(shape, 1, dim.data(), dim.size());
  }
  std::vector<uint8_t> tt;
  append_varint_field(tt, 1, static_cast<uint64_t>(elem_type));
  append_bytes_field(tt, 2, shape.data(), shape.size());
  std::vector<uint8_t> tp;
  append_bytes_field(tp, 1, tt.data(), tt.size());
  std::vector<uint8_t> vi;
  append_str_field(vi, 1, name);
  append_bytes_field(vi, 2, tp.data(), tp.size());
  return vi;
}

struct PbField {
  uint32_t fn, wt;
  size_t raw_start, raw_end;
  size_t val_start, val_end;
};

bool parse_pb_fields(const uint8_t* buf, size_t start, size_t end, std::vector<PbField>& res);

// Parse static tensor shape (-1 for dynamic/unknown dims) from an ONNX ValueInfoProto.
bool parse_value_info_shape(const uint8_t* buf, size_t start, size_t end,
                            std::string& name_out, std::vector<int64_t>& dims_out) {
  name_out.clear();
  dims_out.clear();
  std::vector<PbField> vi, tp, tt, sh, dm;
  if (!parse_pb_fields(buf, start, end, vi)) return false;
  bool has_shape = false;
  for (const auto& f : vi) {
    if (f.fn == 1 && f.wt == 2) {
      name_out.assign(reinterpret_cast<const char*>(buf + f.val_start), f.val_end - f.val_start);
    } else if (f.fn == 2 && f.wt == 2 && parse_pb_fields(buf, f.val_start, f.val_end, tp)) {
      for (const auto& tpf : tp) {
        if (tpf.fn == 1 && tpf.wt == 2 && parse_pb_fields(buf, tpf.val_start, tpf.val_end, tt)) {
          for (const auto& ttf : tt) {
            if (ttf.fn == 2 && ttf.wt == 2 && parse_pb_fields(buf, ttf.val_start, ttf.val_end, sh)) {
              has_shape = true;
              for (const auto& shf : sh) {
                if (shf.fn == 1 && shf.wt == 2 && parse_pb_fields(buf, shf.val_start, shf.val_end, dm)) {
                  int64_t d = -1;
                  for (const auto& df : dm) {
                    if (df.fn == 1 && df.wt == 0) {
                      size_t vi_i = df.val_start;
                      uint64_t v = 0;
                      if (read_varint(buf, df.val_end, vi_i, v)) d = static_cast<int64_t>(v);
                    }
                  }
                  dims_out.push_back(d);
                }
              }
            }
          }
        }
      }
    }
  }
  return !name_out.empty() && has_shape;
}

struct IntInitInfo {
  int32_t data_type = 0;  // 6=INT32, 7=INT64
  std::vector<int64_t> dims;
  std::vector<int64_t> values;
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

  int replaced = 0, fixed_gather = 0, stripped_nodes = 0, removed_opset = 0;
  bool single_subgraph = false;
  std::vector<PbField> sub_fields, node_fields, attr_fields;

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
      // GraphProto: 2-pass streaming rewrite (< 8 MB RAM instead of 2.3 GB!)
      if (!parse_pb_fields(data, f.val_start, f.val_end, sub_fields)) {
        ofs.close();
        munmap(mapped, sz);
        return env->NewStringUTF("ERR: corrupt ONNX GraphProto");
      }

      // Collect static tensor shapes (from value_info/input/output/initializer) and small
      // integer initializers that contain negative values.
      // Why: ORT QNN EP normalizes negative Gather/GatherND constant indices in-place under
      // the shared initializer name (and ORT CSE re-merges identical -1 constants), so when
      // a model shares val = [-1] across axes of different lengths (e.g. Impala 1.2 dim=32,
      // dim=1, and dim=288), QNN resolves -1 once to 287 and returns out-of-bounds zeros for
      // the smaller tensors (collapsing point_policy LayerNorm to constant norm.bias).
      // Canonicalizing negative indices to exact non-negative integers eliminates the bug
      // completely with zero runtime ops and zero latency overhead.
      std::unordered_map<std::string, std::vector<int64_t>> tensor_shapes;
      std::unordered_map<std::string, std::vector<int64_t>> input_shapes;
      std::unordered_map<std::string, std::vector<int64_t>> output_shapes;
      std::unordered_map<std::string, IntInitInfo> neg_int_inits;
      for (const auto& gf : sub_fields) {
        if ((gf.fn == 11 || gf.fn == 12 || gf.fn == 13) && gf.wt == 2) {
          std::string tname;
          std::vector<int64_t> dims;
          if (parse_value_info_shape(data, gf.val_start, gf.val_end, tname, dims)) {
            if (gf.fn == 11) input_shapes[tname] = dims;
            else if (gf.fn == 12) output_shapes[tname] = dims;
            tensor_shapes[tname] = std::move(dims);
          }
        } else if (gf.fn == 5 && gf.wt == 2 && parse_pb_fields(data, gf.val_start, gf.val_end, node_fields)) {
          std::string tname;
          int32_t dtype = 0;
          std::vector<int64_t> dims;
          size_t raw_s = 0, raw_e = 0;
          std::vector<int64_t> field_ints;
          for (const auto& tf : node_fields) {
            if (tf.fn == 8 && tf.wt == 2) {
              tname.assign(reinterpret_cast<const char*>(data + tf.val_start), tf.val_end - tf.val_start);
            } else if (tf.fn == 2 && tf.wt == 0) {
              size_t vi = tf.val_start;
              uint64_t v = 0;
              if (read_varint(data, tf.val_end, vi, v)) dtype = static_cast<int32_t>(v);
            } else if (tf.fn == 1) {
              if (tf.wt == 0) {
                size_t vi = tf.val_start;
                uint64_t v = 0;
                if (read_varint(data, tf.val_end, vi, v)) dims.push_back(static_cast<int64_t>(v));
              } else if (tf.wt == 2) {
                size_t vi = tf.val_start;
                while (vi < tf.val_end) {
                  uint64_t v = 0;
                  if (!read_varint(data, tf.val_end, vi, v)) break;
                  dims.push_back(static_cast<int64_t>(v));
                }
              }
            } else if (tf.fn == 9 && tf.wt == 2) {
              raw_s = tf.val_start;
              raw_e = tf.val_end;
            } else if ((tf.fn == 4 || tf.fn == 7) && (tf.wt == 0 || tf.wt == 2)) {
              size_t vi = tf.val_start;
              while (vi < tf.val_end) {
                uint64_t v = 0;
                if (!read_varint(data, tf.val_end, vi, v)) break;
                int64_t sv = (tf.fn == 4) ? static_cast<int64_t>(static_cast<int32_t>(v))
                                          : static_cast<int64_t>(v);
                field_ints.push_back(sv);
              }
            }
          }
          if (!tname.empty()) {
            tensor_shapes[tname] = dims;
            if (dtype == 6 || dtype == 7) {
              std::vector<int64_t> vals;
              const size_t raw_len = raw_e - raw_s;
              if (raw_len > 0) {
                const size_t elem_sz = (dtype == 6) ? sizeof(int32_t) : sizeof(int64_t);
                const size_t count = raw_len / elem_sz;
                if (count > 0 && count <= 4096 && count * elem_sz == raw_len) {
                  vals.resize(count);
                  for (size_t k = 0; k < count; ++k) {
                    if (dtype == 6) {
                      int32_t x = 0;
                      std::memcpy(&x, data + raw_s + k * 4, 4);
                      vals[k] = x;
                    } else {
                      int64_t x = 0;
                      std::memcpy(&x, data + raw_s + k * 8, 8);
                      vals[k] = x;
                    }
                  }
                }
              } else if (!field_ints.empty() && field_ints.size() <= 4096) {
                vals = std::move(field_ints);
              }
              bool has_neg = false;
              for (int64_t v : vals) {
                if (v < 0) { has_neg = true; break; }
              }
              if (has_neg) {
                neg_int_inits[tname] = IntInitInfo{dtype, dims, std::move(vals)};
              }
            }
          }
        }
      }

      // Check if this model matches the standard comma/sunnypilot bigmodel temporal ring-buffer
      // wrapper (nodes shifting state_img_q/state_desire_q/state_feat_q). Stripping those trivial
      // queue ops collapses 3 HTP EPContext subgraphs + 2 CPU fallback hops + 21 MB/frame state I/O
      // into 1 single fused HTP EPContext call with exact C++ ring buffers in BigModelEngine.
      std::unordered_set<size_t> keep_node_idx;
      const std::unordered_set<std::string> cut_inputs = {
          "cat_2", "_to_copy", "_to_copy_1", "traffic_convention", "action_t"};
      const std::unordered_set<std::string> old_queues = {
          "state_img_q", "new_img", "state_desire_q", "desire", "state_feat_q"};

      auto has_shape = [](const std::unordered_map<std::string, std::vector<int64_t>>& m,
                          const std::string& k, const std::vector<int64_t>& exp) {
        auto it = m.find(k);
        return it != m.end() && it->second == exp;
      };
      const bool shapes_match =
          has_shape(input_shapes, "state_img_q", {2, 5, 6, 128, 256}) &&
          has_shape(input_shapes, "new_img", {2, 6, 128, 256}) &&
          has_shape(input_shapes, "state_desire_q", {132, 1, 8}) &&
          has_shape(input_shapes, "desire", {8}) &&
          has_shape(input_shapes, "state_feat_q", {128, 1, 16384}) &&
          has_shape(input_shapes, "traffic_convention", {1, 2}) &&
          has_shape(input_shapes, "action_t", {1, 2}) &&
          has_shape(output_shapes, "outputs", {1, 18452}) &&
          has_shape(tensor_shapes, "cat_2", {1, 24, 128, 256}) &&
          has_shape(tensor_shapes, "_to_copy", {1, 33, 8}) &&
          has_shape(tensor_shapes, "_to_copy_1", {1, 32, 32, 512});

      if (shapes_match) {
        std::unordered_map<std::string, size_t> producer_of;
        std::unordered_map<size_t, std::vector<std::string>> node_ins;
        for (size_t idx = 0; idx < sub_fields.size(); ++idx) {
          const auto& gf = sub_fields[idx];
          if (gf.fn == 1 && gf.wt == 2 && parse_pb_fields(data, gf.val_start, gf.val_end, node_fields)) {
            std::vector<std::string> ins;
            for (const auto& nf : node_fields) {
              if (nf.fn == 1 && nf.wt == 2) {
                ins.emplace_back(reinterpret_cast<const char*>(data + nf.val_start), nf.val_end - nf.val_start);
              } else if (nf.fn == 2 && nf.wt == 2) {
                std::string o(reinterpret_cast<const char*>(data + nf.val_start), nf.val_end - nf.val_start);
                if (!o.empty()) producer_of[o] = idx;
              }
            }
            node_ins[idx] = std::move(ins);
          }
        }
        std::queue<std::string> q;
        std::unordered_set<std::string> visited_t;
        std::unordered_set<std::string> reached_cuts;
        bool reached_old_q = false;
        q.push("outputs");
        visited_t.insert("outputs");
        while (!q.empty()) {
          std::string cur = std::move(q.front());
          q.pop();
          if (cut_inputs.count(cur)) {
            reached_cuts.insert(cur);
            continue;
          }
          if (old_queues.count(cur)) {
            reached_old_q = true;
            break;
          }
          auto pit = producer_of.find(cur);
          if (pit == producer_of.end()) continue;
          const size_t pidx = pit->second;
          if (!keep_node_idx.insert(pidx).second) continue;
          for (const auto& inp : node_ins[pidx]) {
            if (!inp.empty() && visited_t.insert(inp).second) {
              q.push(inp);
            }
          }
        }
        if (!reached_old_q && reached_cuts.size() == cut_inputs.size() && !keep_node_idx.empty()) {
          single_subgraph = true;
        }
      }

      struct PatchedNode {
        size_t idx;
        std::vector<uint8_t> bytes;
      };
      std::vector<PatchedNode> patches;
      std::vector<uint8_t> extra_inits;
      std::vector<uint8_t> extra_io;
      size_t new_graph_len = 0;

      for (size_t idx = 0; idx < sub_fields.size(); ++idx) {
        const auto& gf = sub_fields[idx];
        bool patched = false;
        if (single_subgraph) {
          if (gf.fn == 1 && !keep_node_idx.count(idx)) {
            patches.push_back({idx, {}});
            stripped_nodes++;
            patched = true;
          } else if (gf.fn == 11 || gf.fn == 12) {
            patches.push_back({idx, {}});
            patched = true;
          } else if (gf.fn == 13 && gf.wt == 2) {
            std::string vname;
            std::vector<int64_t> dummy;
            if (parse_value_info_shape(data, gf.val_start, gf.val_end, vname, dummy) &&
                cut_inputs.count(vname)) {
              patches.push_back({idx, {}});
              patched = true;
            }
          }
        }
        if (!patched && gf.fn == 1 && gf.wt == 2 && parse_pb_fields(data, gf.val_start, gf.val_end, node_fields)) {
          std::string op, dom;
          std::vector<std::string> inputs;
          for (const auto& nf : node_fields) {
            if (nf.fn == 1 && nf.wt == 2) {
              inputs.emplace_back(reinterpret_cast<const char*>(data + nf.val_start), nf.val_end - nf.val_start);
            } else if (nf.fn == 4 && nf.wt == 2) {
              op.assign(reinterpret_cast<const char*>(data + nf.val_start), nf.val_end - nf.val_start);
            } else if (nf.fn == 7 && nf.wt == 2) {
              dom.assign(reinterpret_cast<const char*>(data + nf.val_start), nf.val_end - nf.val_start);
            }
          }
          if (dom == "org.tinygrad" && op == "Contiguous") {
            patched = true;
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
          } else if ((dom.empty() || dom == "ai.onnx") && (op == "Gather" || op == "GatherND") &&
                     inputs.size() >= 2) {
            auto idx_it = neg_int_inits.find(inputs[1]);
            auto shp_it = tensor_shapes.find(inputs[0]);
            if (idx_it != neg_int_inits.end() && shp_it != tensor_shapes.end() && !shp_it->second.empty()) {
              int64_t axis = 0;
              int64_t batch_dims = 0;
              for (const auto& nf : node_fields) {
                if (nf.fn == 5 && nf.wt == 2 && parse_pb_fields(data, nf.val_start, nf.val_end, attr_fields)) {
                  std::string aname;
                  int64_t aval = 0;
                  bool has_i = false;
                  for (const auto& af : attr_fields) {
                    if (af.fn == 1 && af.wt == 2) {
                      aname.assign(reinterpret_cast<const char*>(data + af.val_start), af.val_end - af.val_start);
                    } else if (af.fn == 3 && af.wt == 0) {
                      size_t vi = af.val_start;
                      uint64_t v = 0;
                      if (read_varint(data, af.val_end, vi, v)) {
                        aval = static_cast<int64_t>(v);
                        has_i = true;
                      }
                    }
                  }
                  if (has_i) {
                    if (aname == "axis") axis = aval;
                    else if (aname == "batch_dims") batch_dims = aval;
                  }
                }
              }

              const auto& data_shape = shp_it->second;
              const auto& info = idx_it->second;
              std::vector<int64_t> pos_vals = info.values;
              bool changed = false;
              bool ok_canon = true;

              if (op == "Gather") {
                int64_t ax = axis < 0 ? axis + static_cast<int64_t>(data_shape.size()) : axis;
                if (ax >= 0 && ax < static_cast<int64_t>(data_shape.size()) && data_shape[ax] > 0) {
                  const int64_t dim = data_shape[ax];
                  for (auto& v : pos_vals) {
                    if (v < 0) {
                      v += dim;
                      changed = true;
                    }
                    if (v < 0 || v >= dim) ok_canon = false;
                  }
                } else {
                  ok_canon = false;
                }
              } else {  // GatherND
                const int64_t k = info.dims.empty() ? 0 : info.dims.back();
                if (k > 0 && batch_dims >= 0 &&
                    batch_dims + k <= static_cast<int64_t>(data_shape.size()) &&
                    (pos_vals.size() % static_cast<size_t>(k)) == 0) {
                  for (size_t pos = 0; pos < pos_vals.size(); ++pos) {
                    const int64_t d_idx = batch_dims + static_cast<int64_t>(pos % static_cast<size_t>(k));
                    const int64_t dim = data_shape[d_idx];
                    if (dim <= 0) { ok_canon = false; break; }
                    if (pos_vals[pos] < 0) {
                      pos_vals[pos] += dim;
                      changed = true;
                    }
                    if (pos_vals[pos] < 0 || pos_vals[pos] >= dim) ok_canon = false;
                  }
                } else {
                  ok_canon = false;
                }
              }

              if (ok_canon && changed) {
                const std::string uname = "__rbm_gpos_" + std::to_string(fixed_gather);
                std::vector<uint8_t> t_proto;
                if (info.data_type == 6) {
                  std::vector<int32_t> raw32(pos_vals.size());
                  for (size_t k = 0; k < pos_vals.size(); ++k) raw32[k] = static_cast<int32_t>(pos_vals[k]);
                  t_proto = make_tensor_proto(uname, 6, info.dims, raw32.data(), raw32.size() * sizeof(int32_t));
                } else {
                  t_proto = make_tensor_proto(uname, 7, info.dims, pos_vals.data(), pos_vals.size() * sizeof(int64_t));
                }
                append_bytes_field(extra_inits, 5, t_proto.data(), t_proto.size());

                std::vector<uint8_t> nn;
                int in_i = 0;
                for (const auto& nf : node_fields) {
                  if (nf.fn == 1 && nf.wt == 2) {
                    if (in_i == 1) append_str_field(nn, 1, uname);
                    else nn.insert(nn.end(), data + nf.raw_start, data + nf.raw_end);
                    in_i++;
                  } else {
                    nn.insert(nn.end(), data + nf.raw_start, data + nf.raw_end);
                  }
                }
                std::vector<uint8_t> wrapped;
                append_bytes_field(wrapped, 1, nn.data(), nn.size());
                new_graph_len += wrapped.size();
                patches.push_back({idx, std::move(wrapped)});
                fixed_gather++;
                patched = true;
              }
            }
          }
        }
        if (!patched) {
          new_graph_len += (gf.raw_end - gf.raw_start);
        }
      }

      if (single_subgraph) {
        auto emit_in = [&](const std::string& nm, int32_t dt, const std::vector<int64_t>& d) {
          auto vi = make_value_info_proto(nm, dt, d);
          append_bytes_field(extra_io, 11, vi.data(), vi.size());
        };
        emit_in("cat_2", 2, {1, 24, 128, 256});
        emit_in("_to_copy", 10, {1, 33, 8});
        emit_in("_to_copy_1", 10, {1, 32, 32, 512});
        emit_in("traffic_convention", 1, {1, 2});
        emit_in("action_t", 1, {1, 2});
        auto vo = make_value_info_proto("outputs", 1, {1, 18452});
        append_bytes_field(extra_io, 12, vo.data(), vo.size());
      }

      new_graph_len += extra_inits.size() + extra_io.size();

      // Stream GraphProto header + fields + canonicalized index initializers directly to disk
      write_varint_stream(ofs, (uint64_t(7) << 3) | 2);
      write_varint_stream(ofs, new_graph_len);
      size_t p_cursor = 0;
      for (size_t idx = 0; idx < sub_fields.size(); ++idx) {
        if (p_cursor < patches.size() && patches[p_cursor].idx == idx) {
          const auto& pb = patches[p_cursor].bytes;
          if (!pb.empty()) ofs.write(reinterpret_cast<const char*>(pb.data()), pb.size());
          p_cursor++;
        } else {
          const auto& gf = sub_fields[idx];
          ofs.write(reinterpret_cast<const char*>(data + gf.raw_start), gf.raw_end - gf.raw_start);
        }
      }
      if (!extra_inits.empty()) {
        ofs.write(reinterpret_cast<const char*>(extra_inits.data()), extra_inits.size());
      }
      if (!extra_io.empty()) {
        ofs.write(reinterpret_cast<const char*>(extra_io.data()), extra_io.size());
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
  LOGI("Cleaned ONNX %zu -> %zu bytes (replaced=%d, fixed_gather=%d, stripped=%d, single_sg=%d, removed_opset=%d)",
       sz, out_sz, replaced, fixed_gather, stripped_nodes, single_subgraph ? 1 : 0, removed_opset);
  char msg[192];
  std::snprintf(msg, sizeof(msg), "OK: replaced=%d gather_fix=%d stripped=%d opset=%d",
                replaced, fixed_gather, stripped_nodes, removed_opset);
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
      {"vtcm_mb", "8"},
      {"extended_udma", "1"},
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

  LOGI("Engine ready (load=%.1fms shm=%d fast_ring=%d), listening on :%d",
       engine->load_ms(), engine->using_shm() ? 1 : 0, engine->fast_ring_mode() ? 1 : 0, port);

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
  const double idle_ms = (s.client_connected && s.last_frame_ts_ms > 0.0)
      ? std::max(0.0, rbm::now_ms() - s.last_frame_ts_ms)
      : 0.0;
  char buf[768];
  std::snprintf(buf, sizeof(buf),
                "running=%d|connected=%d|frames=%llu|infer=%.2f|avg=%.2f|rx=%.2f|avg_rx=%.2f|"
                "max_rx=%.2f|max_infer=%.2f|max_gap=%.1f|fps=%.2f|mbps=%.0f|"
                "drops=%llu|drops10=%u|reconn=%u|reconn60=%u|nf_err=%u|idle=%.0f|"
                "load=%.1f|shm=%d|err=%s",
                s.running ? 1 : 0,
                s.client_connected ? 1 : 0,
                static_cast<unsigned long long>(s.frames),
                s.last_infer_ms,
                s.avg_infer_ms,
                s.last_recv_ms,
                s.avg_recv_ms,
                s.max_recv_10s_ms,
                s.max_infer_10s_ms,
                s.max_gap_10s_ms,
                s.fps,
                s.link_mbps,
                static_cast<unsigned long long>(s.total_drops),
                s.recent_drops_10s,
                s.reconnects,
                s.recent_reconnects_60s,
                s.non_finite_errs,
                idle_ms,
                s.load_ms,
                s.using_shm ? 1 : 0,
                err.c_str());
  return env->NewStringUTF(buf);
}
