#include "engine.h"
#include "expert_pack.h"
#include "expert_store.h"
#include "kv_file.h"
#include "gpu_offload.h"
#include "steering.h"
#include "resident_weights.h"
#include <string_view>
#include "ggml-cpu.h"
#include "gguf.h"
#include "jinja/parser.h"
#include "llama-context.h"
#include "llama-ext.h"
#include "jinja/runtime.h"
#include "json.h"
#include "hash/hash.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <fstream>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <vector>
#ifdef __ANDROID__
#include <android/log.h>
#endif
#ifndef _WIN32
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <sched.h>
#endif
#if defined(__aarch64__) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace eqt {
namespace {
using Clock = std::chrono::steady_clock;
double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
int integer(const Json &j, const char *key, int fallback, int low, int high) {
    const Json value = j.contains(key) ? j.at(key) : Json(fallback);
    if (!value.is_number_integer() || value < low || value > high) {
        throw std::invalid_argument(std::string(key) + " outside supported range");
    }
    return value.get<int>();
}

void lookup_drafts(const std::vector<llama_token> &history, int maximum, std::vector<llama_token> &drafts) {
    drafts.clear();
    if (maximum <= 0 || history.size() < 4) {
        return;
    }
    // A match must precede the current suffix and have a known continuation. Longest, then most recent wins.
    for (size_t length = std::min<size_t>(8, history.size() - 1); length >= 3; --length) {
        for (size_t end = history.size() - 1; end >= length; --end) {
            if (std::equal(history.end() - length, history.end(), history.begin() + end - length)) {
                // Overlapping matches repeat with period history.size() - end. Once a source index reaches
                // the current end, its continuation is an already proposed token from that same period.
                for (int i = 0; i < maximum; ++i) {
                    const size_t index = end + i;
                    drafts.push_back(index < history.size() ? history[index] : drafts[index - history.size()]);
                }
                return;
            }
        }
    }
}
std::string metadata(llama_model *model, const char *key) {
    const int count = llama_model_meta_val_str(model, key, nullptr, 0);
    if (count < 0) {
        return {};
    }
    std::string result(count + 1, '\0');
    llama_model_meta_val_str(model, key, result.data(), result.size());
    result.resize(count);
    return result;
}
std::string piece(const llama_vocab *vocab, llama_token token) {
    if (token == LLAMA_TOKEN_NULL) {
        return {};
    }
    char buffer[256];
    int count = llama_token_to_piece(vocab, token, buffer, sizeof(buffer), 0, true);
    if (count >= 0) {
        return {buffer, static_cast<size_t>(count)};
    }
    std::string result(-count, '\0');
    count = llama_token_to_piece(vocab, token, result.data(), static_cast<int>(result.size()), 0, true);
    if (count < 0) {
        throw std::runtime_error("Cannot decode token");
    }
    result.resize(count);
    return result;
}
// Routed banks (routed_bank_pattern) are streamed by ExpertStore; everything else is read into ordinary CPU
// buffers at load.
// Lookup tables read a few rows per token and mapped from the file with expert streaming: the token embedding
// (optional) and the PLE n-gram hash table of qwen4exp (27 GB in Qwen3.8-Flash-Next, larger than RAM).
constexpr const char *token_embedding = "token_embd.weight";
constexpr const char *ngram_embedding = "per_layer_token_embd.weight";

struct CpuFeatures {
    bool known = false, dotprod = false, fp16 = false, sve = false, i8mm = false, sve2 = false, sme = false;
};
CpuFeatures cpu_features() {
    CpuFeatures f;
#if defined(__aarch64__) && defined(__linux__)
    const unsigned long hw = getauxval(AT_HWCAP), hw2 = getauxval(AT_HWCAP2);
    f.known = true;
    f.dotprod = hw & HWCAP_ASIMDDP;
    f.fp16 = (hw & HWCAP_FPHP) && (hw & HWCAP_ASIMDHP);
    f.sve = hw & HWCAP_SVE;
    f.i8mm = hw2 & HWCAP2_I8MM;
    f.sve2 = hw2 & HWCAP2_SVE2;
    f.sme = hw2 & HWCAP2_SME;
#endif
    return f;
}
Json features_json(const CpuFeatures &f) {
    if (!f.known) {
        return nullptr;
    }
    return {{"dotprod", f.dotprod}, {"fp16", f.fp16}, {"sve", f.sve},
            {"i8mm", f.i8mm},       {"sve2", f.sve2}, {"sme", f.sme}};
}

std::string cpu_variant = "static";
std::string backend_error;
#ifdef GGML_BACKEND_DL
// GGML's Android variant list (ggml/src/CMakeLists.txt), ordered by its aarch64 score. A variant is
// eligible only when HWCAP reports every feature it was compiled with.
struct Variant {
    const char *name;
    bool dotprod, fp16, sve, i8mm, sve2, sme;
};
constexpr Variant variants[] = {
    {"android_armv9.2_2", true, true, true, true, true, true},
    {"android_armv9.2_1", true, true, true, true, false, true},
    {"android_armv9.0_1", true, true, false, true, true, false},
    {"android_armv8.6_1", true, true, false, true, false, false},
    {"android_armv8.2_2", true, true, false, false, false, false},
    {"android_armv8.2_1", true, false, false, false, false, false},
    {"android_armv8.0_1", false, false, false, false, false, false},
};
bool supported(const Variant &v, const CpuFeatures &f) {
    return (!v.dotprod || f.dotprod) && (!v.fp16 || f.fp16) && (!v.sve || f.sve) && (!v.i8mm || f.i8mm) &&
           (!v.sve2 || f.sve2) && (!v.sme || f.sme);
}
void load_cpu_backend() {
    const auto features = cpu_features();
    const char *requested = std::getenv("EQT_CPU_VARIANT");
    const std::string wanted = requested && *requested ? requested : "auto";
    for (const auto &variant : variants) {
        if ((wanted == "auto" && supported(variant, features)) || wanted == variant.name) {
            if (!supported(variant, features)) {
                backend_error = "CPU lacks features required by " + wanted;
                return;
            }
            // A bare soname resolves through LD_LIBRARY_PATH (CLI) or the APK linker namespace (app).
            const std::string library = std::string("libggml-cpu-") + variant.name + ".so";
            if (!ggml_backend_load(library.c_str())) {
                backend_error = "Cannot load " + library;
                return;
            }
            cpu_variant = variant.name;
            return;
        }
    }
    backend_error = "Unknown EQT_CPU_VARIANT: " + wanted;
}
#endif

// Without OpenMP, a context with no attached pool makes GGML spawn and join worker threads for every
// graph compute; expert streaming splits each token's graph at every routed layer.
struct ThreadpoolApi {
    decltype(&ggml_threadpool_new) create = nullptr;
    decltype(&ggml_threadpool_free) destroy = nullptr;
};
ThreadpoolApi threadpool_api() {
    // The CPU backend registry resolves both static builds and the dynamically loaded ISA variant.
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
    if (!reg) {
        return {};
    }
    return {reinterpret_cast<decltype(&ggml_threadpool_new)>(ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new")),
            reinterpret_cast<decltype(&ggml_threadpool_free)>(ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free"))};
}

// Four-row GEMV kernels for the named weight types (patch 0002), bitwise equal to GGML's one-row kernels. The switch
// is process-wide, so every load sets it; returns the types that got one (null when the CPU backend has no switch).
Json set_row_kernels(const Json &names) {
    if (!names.is_array()) {
        throw std::invalid_argument("row_kernels must be an array of weight type names");
    }
    uint64_t wanted = 0;
    for (const auto &name : names) {
        const std::string type = name.get<std::string>();
        int t = 0;
        while (t < GGML_TYPE_COUNT && type != (ggml_type_name(static_cast<ggml_type>(t)) ? ggml_type_name(static_cast<ggml_type>(t)) : "")) {
            ++t;
        }
        if (t == GGML_TYPE_COUNT) {
            throw std::invalid_argument("row_kernels: unknown weight type " + type);
        }
        wanted |= 1ull << t;
    }
    using Setter = uint64_t (*)(uint64_t);
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
    const auto setter = reg ? reinterpret_cast<Setter>(ggml_backend_reg_get_proc_address(reg, "ggml_cpu_set_row_kernels")) : nullptr;
    if (!setter) {
        return nullptr;
    }
    const uint64_t active = wanted & setter(wanted);
    Json types = Json::array();
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        if (active >> t & 1) {
            types.push_back(ggml_type_name(static_cast<ggml_type>(t)));
        }
    }
    return types;
}

// CPUs this process may run on now; 0 when unknown. Android moves a backgrounded app, even one with a foreground
// service, into a smaller cpuset (on the Galaxy S24+, the four little cores), which narrows every thread's affinity.
int allowed_cpus() {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    return sched_getaffinity(0, sizeof(set), &set) == 0 ? CPU_COUNT(&set) : 0;
#else
    return 0;
#endif
}

// Supplies tensor bytes for llama_model_init_from_user: routed banks are registered with the store,
// all other tensors are read once into the resident host buffers llama allocated.
// The weights the expert store's lookahead reads (ExpertStore::add_router_tensor).
bool lookahead_weight(const char *name) {
    static constexpr const char *suffixes[] = {".ffn_gate_inp.weight", ".post_attention_norm.weight",
                                               ".hc_ffn_norm.weight", ".hc_ffn_down.weight", ".hc_ffn_up.weight",
                                               ".hc_ffn_down_inject.weight"};
    const size_t length = std::strlen(name);
    return std::any_of(std::begin(suffixes), std::end(suffixes), [&](const char *suffix) {
        const size_t n = std::strlen(suffix);
        return length > n && std::strcmp(name + length - n, suffix) == 0;
    });
}

struct TensorLoader {
    gguf_context *meta;
    ggml_context *shapes;
    std::ifstream file;
    ExpertStore *store;
    const std::atomic_bool &cancelled;
    const Emit &progress;
    uint64_t total = 0, done = 0;
    int last = -1;
    std::string error{};
    ResidentWeights *resident_weights = nullptr;

    static void set(ggml_tensor *tensor, void *opaque) {
        auto &loader = *static_cast<TensorLoader *>(opaque);
        if (!loader.error.empty() || loader.cancelled.load()) {
            return;
        }
        if (loader.resident_weights && !loader.resident_weights->error().empty()) {
            loader.error = loader.resident_weights->error();
            return;
        }
        try {
            loader.load(tensor);
        } catch (const std::exception &e) {
            loader.error = e.what();
        }
    }
    void load(ggml_tensor *tensor) {
        const char *name = ggml_get_name(tensor);
        const int64_t id = gguf_find_tensor(meta, name);
        const ggml_tensor *stored = ggml_get_tensor(shapes, name);
        if (id < 0 || !stored) {
            throw std::runtime_error(
                std::string("Tensor is not stored in the file (virtual tensors are unsupported with "
                            "expert streaming): ") +
                name);
        }
        if (store->maps(tensor)) {
            // File-backed, loaded on use. Without the file's tensor list, qwen4exp sizes its PLE table by the
            // rows its hash heads can address, a prefix of the converter's padded table.
            if (stored->type != tensor->type || stored->ne[0] != tensor->ne[0] || ggml_nbytes(tensor) > ggml_nbytes(stored) ||
                !ggml_is_contiguous(tensor)) {
                throw std::runtime_error(std::string("Mapped tensor is not a prefix of the file's: ") + name);
            }
            return;
        }
        // Element counts, not shapes: the architecture may view a stored vector as a matrix (qwen4exp loads its
        // [n_embd * streams] norm weights as [n_embd, streams]).
        if (stored->type != tensor->type || ggml_nelements(stored) != ggml_nelements(tensor) ||
            ggml_nbytes(stored) != ggml_nbytes(tensor)) {
            throw std::runtime_error(std::string("Tensor type or shape differs from the file: ") + name);
        }
        const uint64_t offset = gguf_get_data_offset(meta) + gguf_get_tensor_offset(meta, id);
        const size_t size = ggml_nbytes(tensor);
        if (store->owns(tensor)) {
            store->add_bank(tensor, offset);
            return;
        }
        file.seekg(static_cast<std::streamoff>(offset));
        std::vector<char> staging;
        if (ggml_backend_buffer_is_host(tensor->buffer)) {
            const auto base = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(tensor->buffer));
            const auto address = reinterpret_cast<uintptr_t>(tensor->data);
            const size_t capacity = ggml_backend_buffer_get_size(tensor->buffer);
            if (address < base || address - base > capacity || size > capacity - (address - base)) {
                throw std::runtime_error(std::string("Resident tensor exceeds its allocated buffer: ") + name);
            }
            file.read(static_cast<char *>(tensor->data), static_cast<std::streamsize>(size));
        } else {
            staging.resize(size);
            file.read(staging.data(), static_cast<std::streamsize>(size));
            ggml_backend_tensor_set(tensor, staging.data(), 0, size);
        }
        if (!file) {
            throw std::runtime_error(std::string("Short read for tensor ") + name);
        }
        store->add_router_tensor(tensor, staging.empty() ? nullptr : staging.data());
        done += size;
        const int percent = total ? static_cast<int>(done * 100 / total) : 100;
        if (progress && percent != last) {
            last = percent;
            progress(std::to_string(percent));
        }
    }
};

double percentile(std::vector<double> values, double q) {
    if (values.empty()) {
        return 0;
    }
    std::sort(values.begin(), values.end());
    return values[static_cast<size_t>(std::ceil(q * values.size())) - 1];
}
// GGUF integer metadata: a scalar, or the largest element of a per-layer array; -1 when absent.
int64_t gguf_integer(const gguf_context *meta, const std::string &key) {
    const int64_t id = gguf_find_key(meta, key.c_str());
    if (id < 0) {
        return -1;
    }
    const auto element = [](gguf_type type, const void *data, size_t i) -> int64_t {
        switch (type) {
        case GGUF_TYPE_UINT8: return static_cast<const uint8_t *>(data)[i];
        case GGUF_TYPE_INT8: return static_cast<const int8_t *>(data)[i];
        case GGUF_TYPE_UINT16: return static_cast<const uint16_t *>(data)[i];
        case GGUF_TYPE_INT16: return static_cast<const int16_t *>(data)[i];
        case GGUF_TYPE_UINT32: return static_cast<const uint32_t *>(data)[i];
        case GGUF_TYPE_INT32: return static_cast<const int32_t *>(data)[i];
        case GGUF_TYPE_UINT64: return static_cast<int64_t>(static_cast<const uint64_t *>(data)[i]);
        case GGUF_TYPE_INT64: return static_cast<const int64_t *>(data)[i];
        default: return -1;
        }
    };
    if (gguf_get_kv_type(meta, id) != GGUF_TYPE_ARRAY) {
        return element(gguf_get_kv_type(meta, id), gguf_get_val_data(meta, id), 0);
    }
    if (gguf_get_arr_type(meta, id) == GGUF_TYPE_STRING) {
        return -1;
    }
    int64_t widest = -1;
    for (size_t i = 0; i < gguf_get_arr_n(meta, id); ++i) {
        widest = std::max(widest, element(gguf_get_arr_type(meta, id), gguf_get_arr_data(meta, id), i));
    }
    return widest;
}

struct ContextCost {
    int64_t trained = -1;            // <arch>.context_length; -1 when the file does not say
    uint64_t kv_bytes_per_token = 0; // F16 keys and values of full-attention layers; 0 when unknown
    uint64_t attention_bytes_per_token = 0; // of which the attention keys and values (kv_file_dir puts them on storage)
};

// Hybrid models (<arch>.full_attention_interval) keep fixed-size recurrent state in the other layers, so only
// every interval-th layer grows with context; MTP blocks counted in block_count are included, which slightly
// overestimates. Without attention metadata there is no estimate.
ContextCost context_cost(const gguf_context *meta) {
    ContextCost cost;
    const int64_t id = gguf_find_key(meta, "general.architecture");
    if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_STRING) {
        return cost;
    }
    const std::string arch = gguf_get_val_str(meta, id);
    const auto value = [&](const char *suffix) { return gguf_integer(meta, arch + suffix); };
    cost.trained = value(".context_length");
    const int64_t layers = value(".block_count"), heads = value(".attention.head_count");
    const int64_t embedding = value(".embedding_length"), interval = value(".full_attention_interval");
    int64_t kv_heads = value(".attention.head_count_kv"), key = value(".attention.key_length");
    if (kv_heads <= 0) {
        kv_heads = heads;
    }
    if (key <= 0 && heads > 0 && embedding > 0) {
        key = embedding / heads;
    }
    const int64_t val = value(".attention.value_length") > 0 ? value(".attention.value_length") : key;
    if (layers <= 0 || kv_heads <= 0 || key <= 0) {
        return cost;
    }
    const int64_t attention_layers = interval > 1 ? (layers + interval - 1) / interval : layers;
    cost.kv_bytes_per_token = static_cast<uint64_t>(attention_layers * kv_heads * (key + val) * 2);
    cost.attention_bytes_per_token = cost.kv_bytes_per_token;
    // A sparse-attention indexer (qwen4exp QSA) keeps one F16 key row per attention cell; with pooled blocks the
    // row holds the raw and the pooled key.
    if (const int64_t indexer_key = value(".attention.indexer.key_length"); indexer_key > 0) {
        const int64_t row = value(".attention.compress_ratios") > 0 ? 2 * indexer_key : indexer_key;
        cost.kv_bytes_per_token += static_cast<uint64_t>(attention_layers * row * 2);
    }
    return cost;
}

// Whole-process CPU accounting (all threads, including expert I/O workers); null where unavailable.
Json process_cpu() {
    Json result = {{"user_ms", nullptr},          {"system_ms", nullptr},
                   {"minor_faults", nullptr},     {"major_faults", nullptr},
                   {"voluntary_switches", nullptr}, {"involuntary_switches", nullptr}};
#ifndef _WIN32
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        result["user_ms"] = usage.ru_utime.tv_sec * 1e3 + usage.ru_utime.tv_usec / 1e3;
        result["system_ms"] = usage.ru_stime.tv_sec * 1e3 + usage.ru_stime.tv_usec / 1e3;
        result["minor_faults"] = usage.ru_minflt;
        result["major_faults"] = usage.ru_majflt;
        result["voluntary_switches"] = usage.ru_nvcsw;
        result["involuntary_switches"] = usage.ru_nivcsw;
    }
#endif
    return result;
}

Json counter_delta(const Json &before, const Json &after) {
    Json delta = Json::object();
    for (const auto &[key, value] : after.items()) {
        delta[key] = value.is_null() || before.at(key).is_null() ? Json(nullptr)
                                                                  : Json(value.get<double>() - before.at(key).get<double>());
    }
    return delta;
}

void log_line(ggml_log_level level, const char *text, void *) {
    if (level == GGML_LOG_LEVEL_DEBUG) {
        return;
    }
#ifdef __ANDROID__
    __android_log_write(level == GGML_LOG_LEVEL_ERROR ? ANDROID_LOG_ERROR : ANDROID_LOG_INFO, "Equity", text);
#else
    std::fputs(text, stderr);
#endif
}

constexpr size_t max_images_per_request = 8;

// Chat messages for the template: content parts are flattened to one string in which every image is the media
// marker that mtmd_tokenize later replaces with that image's embeddings, in order.
struct ChatInput {
    Json messages = Json::array();
    std::vector<std::string> images;
};
ChatInput chat_input(const Json &messages) {
    if (!messages.is_array() || messages.empty() || messages.size() > 128) {
        throw std::invalid_argument("messages must contain 1..128 messages");
    }
    ChatInput input;
    for (const auto &message : messages) {
        const auto role = message.at("role").get<std::string>();
        if (role != "system" && role != "user" && role != "assistant") {
            throw std::invalid_argument("Only system/user/assistant roles are supported");
        }
        const auto &content = message.at("content");
        std::string text;
        if (content.is_string()) {
            text = content.get<std::string>();
        } else if (content.is_array()) {
            for (const auto &part : content) {
                const auto type = part.at("type").get<std::string>();
                if (type == "text") {
                    text += part.at("text").get<std::string>();
                } else if (type == "image") {
                    if (role != "user") {
                        throw std::invalid_argument("Images are supported in user messages only");
                    }
                    if (input.images.size() == max_images_per_request) {
                        throw std::invalid_argument("At most " + std::to_string(max_images_per_request) +
                                                    " images per request");
                    }
                    input.images.push_back(part.at("path").get<std::string>());
                    text += mtmd_default_marker();
                } else {
                    throw std::invalid_argument("Unsupported content part: " + type);
                }
            }
        } else {
            throw std::invalid_argument("content must be a string or an array of parts");
        }
        if (text.size() > 1024 * 1024) {
            throw std::invalid_argument("Message exceeds 1 MiB");
        }
        input.messages.push_back({{"role", role}, {"content", std::move(text)}});
    }
    return input;
}

using MediaContext = std::unique_ptr<mtmd_context, decltype(&mtmd_free)>;
using MediaChunks = std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)>;

// Decode wall time by GGML operation and weight type (request "profile_ops"), measured on compute thread 0
// through the CPU backend's per-node hook: from one node's start to the next one's, so a node's time includes
// the barrier that ends it. The gap across a graph split (the expert store's callback, the next launch) is
// counted on the split's last node. Instrumentation only; the hook never computes a node.
struct OpProfile {
    std::vector<double> ms = std::vector<double>(size_t{GGML_OP_COUNT} * GGML_TYPE_COUNT);
    std::vector<uint64_t> count = std::vector<uint64_t>(size_t{GGML_OP_COUNT} * GGML_TYPE_COUNT);
    int last = -1;
    std::chrono::steady_clock::time_point at;

    static bool hook(ggml_tensor *node, int ith, int, void *user) {
        if (ith == 0) {
            auto &profile = *static_cast<OpProfile *>(user);
            const auto now = std::chrono::steady_clock::now();
            if (profile.last >= 0) {
                profile.ms[profile.last] += std::chrono::duration<double, std::milli>(now - profile.at).count();
                ++profile.count[profile.last];
            }
            const ggml_type type = node->src[0] ? node->src[0]->type : node->type;
            profile.last = static_cast<int>(node->op) * GGML_TYPE_COUNT + static_cast<int>(type);
            profile.at = now;
        }
        return false;
    }
    Json finish(size_t tokens) const {
        std::vector<int> order;
        for (int i = 0; i < static_cast<int>(ms.size()); ++i) {
            if (count[i]) {
                order.push_back(i);
            }
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return ms[a] > ms[b]; });
        Json rows = Json::array();
        const double per = tokens ? 1.0 / static_cast<double>(tokens) : 0.0;
        for (const int i : order) {
            rows.push_back({{"op", ggml_op_desc_name(i / GGML_TYPE_COUNT)},
                            {"type", ggml_type_name(static_cast<ggml_type>(i % GGML_TYPE_COUNT))},
                            {"ms_per_token", ms[i] * per},
                            {"nodes_per_token", static_cast<double>(count[i]) * per}});
        }
        return rows;
    }
    static const char *ggml_op_desc_name(int op) { return ggml_op_name(static_cast<ggml_op>(op)); }
};

// The CPU backend's per-node hook (one slot per process), shared by the op profile and the expert store's
// in-graph top-k. GPU mode installs its own hook and uses neither.
struct NodeHooks {
    using Setter = void (*)(bool (*)(ggml_tensor *, int, int, void *), void *);
    Setter setter = nullptr;
    OpProfile *profile = nullptr;
    ExpertStore *store = nullptr;
    bool installed = false;

    NodeHooks() = default;
    NodeHooks(const NodeHooks &) = delete;
    NodeHooks &operator=(const NodeHooks &) = delete;
    ~NodeHooks() {
        profile = nullptr;
        store = nullptr;
        update();
    }
    static bool dispatch(ggml_tensor *node, int ith, int nth, void *user) {
        auto &hooks = *static_cast<NodeHooks *>(user);
        if (hooks.profile) {
            OpProfile::hook(node, ith, nth, hooks.profile);
        }
        return hooks.store && ExpertStore::compute_hook(node, ith, hooks.store);
    }
    bool available() {
        if (!setter) {
            ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
            setter = reg ? reinterpret_cast<Setter>(ggml_backend_reg_get_proc_address(reg, "ggml_cpu_set_external_compute"))
                         : nullptr;
        }
        return setter != nullptr;
    }
    // Installed while a profile or the store uses it.
    void update() {
        const bool wanted = profile || store;
        if (wanted != installed && available()) {
            setter(wanted ? &NodeHooks::dispatch : nullptr, wanted ? this : nullptr);
            installed = wanted;
        }
    }
};

// Host compute buffers of a context (activations of the graph being evaluated). They hold no state between
// evaluations, so the pages a prompt filled can be returned once it is read and refault as zero only where a
// decode graph writes (decode_reclaims_compute).
struct ComputePages {
    std::vector<std::pair<uint8_t *, size_t>> ranges; // whole pages inside each buffer
    uint64_t bytes = 0;

    explicit ComputePages(llama_context *context) {
#ifndef _WIN32
        const auto page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
        ggml_backend_sched_t sched = context->get_sched();
        std::vector<ggml_backend_buffer_t> seen;
        for (int b = 0; b < ggml_backend_sched_get_n_backends(sched); ++b) {
            ggml_backend_t backend = ggml_backend_sched_get_backend(sched, b);
            for (int c = 0;; ++c) {
                ggml_backend_buffer_t buffer = ggml_backend_sched_get_buffer_chunk(sched, backend, c);
                if (!buffer) {
                    break;
                }
                if (!ggml_backend_buffer_is_host(buffer) || std::find(seen.begin(), seen.end(), buffer) != seen.end()) {
                    continue;
                }
                seen.push_back(buffer);
                const auto base = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(buffer));
                const uintptr_t begin = (base + page - 1) / page * page;
                const uintptr_t end = (base + ggml_backend_buffer_get_size(buffer)) / page * page;
                if (begin < end) {
                    ranges.emplace_back(reinterpret_cast<uint8_t *>(begin), end - begin);
                    bytes += end - begin;
                }
            }
        }
#else
        (void)context;
#endif
    }
    void release() const {
#ifndef _WIN32
        for (const auto &[data, size] : ranges) {
            madvise(data, size, MADV_DONTNEED);
        }
#endif
    }
    uint64_t resident() const {
        uint64_t total = 0;
#ifndef _WIN32
        const auto page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        std::vector<unsigned char> map;
        for (const auto &[data, size] : ranges) {
            map.resize(size / page);
            if (mincore(data, size, map.data()) != 0) {
                return bytes; // unknown: lend nothing
            }
            for (const unsigned char flags : map) {
                total += (flags & 1) ? page : 0;
            }
        }
#endif
        return total;
    }
};

// Saved chat sessions (request "session"): the context's KV cache, recurrent state and tokens after a completed
// turn, in llama.cpp's sequence-state file, beside an Equity record of the model and engine that wrote it. A session
// is restored only into the same model and engine, and only when the new prompt extends its tokens.
constexpr const char *session_format = "equity-session";
constexpr int session_version = 1;

struct SessionRequest {
    std::string path;
    bool restore = true, save = true;
    bool force = false; // writes a state the chat's next prompt cannot extend (checks)
};

std::string session_engine() {
    return std::string(EQT_LLAMA_STATE) + "/seq-state-" + std::to_string(LLAMA_STATE_SEQ_VERSION);
}

// The token list at the head of a llama.cpp sequence-state file: magic, version, count, then the tokens.
std::vector<llama_token> session_tokens(const std::string &path) {
    std::ifstream file(std::filesystem::path(path), std::ios::binary);
    uint32_t header[3]{};
    if (!file.read(reinterpret_cast<char *>(header), sizeof(header)) || header[0] != LLAMA_STATE_SEQ_MAGIC ||
        header[1] != LLAMA_STATE_SEQ_VERSION || header[2] > (1u << 22)) {
        throw std::runtime_error("unreadable session");
    }
    std::vector<llama_token> tokens(header[2]);
    if (!file.read(reinterpret_cast<char *>(tokens.data()), static_cast<std::streamsize>(tokens.size() * sizeof(llama_token)))) {
        throw std::runtime_error("truncated session");
    }
    return tokens;
}

void remove_session(const std::string &path) {
    std::error_code ignored;
    std::filesystem::remove(std::filesystem::path(path), ignored);
    std::filesystem::remove(std::filesystem::path(path + ".json"), ignored);
}

} // namespace

Json process_memory() {
    Json result = {{"rss_bytes", nullptr},    {"peak_rss_bytes", nullptr}, {"pss_bytes", nullptr},
                   {"minor_faults", nullptr}, {"major_faults", nullptr},   {"storage_read_bytes", nullptr}};
#ifndef _WIN32
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        for (const auto &[prefix, key] : {std::pair{"VmRSS:", "rss_bytes"}, {"VmHWM:", "peak_rss_bytes"}}) {
            if (line.starts_with(prefix)) {
                result[key] = std::stoull(line.substr(std::char_traits<char>::length(prefix))) * 1024;
            }
        }
    }
    std::ifstream smaps("/proc/self/smaps_rollup");
    while (std::getline(smaps, line)) {
        if (line.starts_with("Pss:")) {
            result["pss_bytes"] = std::stoull(line.substr(4)) * 1024;
        }
    }
    std::ifstream io("/proc/self/io");
    while (std::getline(io, line)) {
        if (line.starts_with("read_bytes:")) {
            result["storage_read_bytes"] = std::stoull(line.substr(11));
        }
    }
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        result["minor_faults"] = usage.ru_minflt;
        result["major_faults"] = usage.ru_majflt;
    }
#endif
    return result;
}

Json gpu_device() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(device, &free, &total);
            return {{"name", ggml_backend_dev_description(device)}, {"memory_free_bytes", free}, {"memory_total_bytes", total}};
        }
    }
    return nullptr;
}

Json window_footprint(const std::string &path, int begin, int end) {
    ggml_context *shapes_context = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> meta{
        gguf_init_from_file(path.c_str(), {/*no_alloc =*/true, /*ctx =*/&shapes_context}), gguf_free};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> shapes{shapes_context, ggml_free};
    if (!meta) {
        throw std::runtime_error("Cannot parse GGUF metadata");
    }
    const int64_t arch_key = gguf_find_key(meta.get(), "general.architecture");
    const std::string arch = arch_key >= 0 && gguf_get_kv_type(meta.get(), arch_key) == GGUF_TYPE_STRING
                                 ? gguf_get_val_str(meta.get(), arch_key) : "";
    const int64_t layers = gguf_integer(meta.get(), arch + ".block_count") -
                           std::max<int64_t>(0, gguf_integer(meta.get(), arch + ".nextn_predict_layers"));
    if (layers <= 0 || begin < 0 || begin >= layers || (end >= 0 && (end <= begin || end > layers))) {
        throw std::invalid_argument("Layer window outside the model");
    }
    const int64_t last = end < 0 ? layers : end;
    const std::regex routed(routed_bank_pattern);
    uint64_t shared = 0, routed_bytes = 0, layer_routed = 0, lookahead = 0;
    std::vector<uint64_t> per_layer(static_cast<size_t>(layers), 0);
    for (int64_t i = 0; i < gguf_get_n_tensors(meta.get()); ++i) {
        const char *name = gguf_get_tensor_name(meta.get(), i);
        const uint64_t bytes = gguf_get_tensor_size(meta.get(), i);
        int layer = -1;
        const bool block = std::sscanf(name, "blk.%d.", &layer) == 1;
        if (block && layer >= layers) {
            continue; // MTP block
        }
        const bool held = block ? layer >= begin && layer < last
                                : std::strcmp(name, token_embedding) == 0 ? begin == 0 : last == layers;
        if (std::regex_search(name, routed)) {
            if (block) {
                per_layer[layer] += bytes;
            }
            routed_bytes += held ? bytes : 0;
        } else if (held && std::strcmp(name, token_embedding) != 0 && std::strcmp(name, ngram_embedding) != 0) {
            shared += bytes;
            lookahead += lookahead_weight(name) ? bytes : 0;
        }
    }
    for (int64_t layer = begin; layer < last; ++layer) {
        layer_routed = std::max(layer_routed, per_layer[layer]);
    }
    return {{"architecture", arch},
            {"layers", layers},
            {"begin", begin},
            {"end", last},
            {"shared_bytes", shared},
            {"routed_bytes", routed_bytes},
            {"largest_layer_routed_bytes", layer_routed},
            {"lookahead_bytes", lookahead},
            {"experts", std::max<int64_t>(0, gguf_integer(meta.get(), arch + ".expert_count"))},
            {"experts_used", std::max<int64_t>(0, gguf_integer(meta.get(), arch + ".expert_used_count"))}};
}

std::string render_chat(const std::string &source, const Json &messages, bool thinking,
                        const std::string &bos, const std::string &eos) {
    if (source.empty()) {
        throw std::invalid_argument("Model has no embedded chat template");
    }
    jinja::lexer lexer;
    auto tokens = lexer.tokenize(source);
    auto program = jinja::parse_from_tokens(tokens);
    jinja::context context(source);
    context.current_time = 0;
    const Json vars = {{"messages", messages},
                       {"add_generation_prompt", true},
                       {"enable_thinking", thinking},
                       {"bos_token", bos},
                       {"eos_token", eos}};
    jinja::global_from_json(context, common_json::parse(vars.dump()), true);
    jinja::runtime runtime(context);
    return jinja::render_string_parts(runtime.gather_string_parts(runtime.execute(program)));
}

// A graph stops when the user cancels or when a compute thread found a failed expert read.
// expert_parallel: the graph's "ffn_moe_remote" nodes add the remote experts' sum to the local one.
struct RemoteHook {
    std::shared_ptr<RemoteExperts> remote;
    ExpertStore *store = nullptr;
};

void add_remote_experts(ggml_tensor *dst, int ith, int, void *user) {
    if (ith != 0) {
        return;
    }
    auto &hook = *static_cast<RemoteHook *>(user);
    const ggml_tensor *local = dst->src[0];
    if (!ggml_is_contiguous(local) || ggml_nbytes(local) != ggml_nbytes(dst)) {
        hook.store->abort("Expert parallelism needs a contiguous expert sum");
        return;
    }
    std::memcpy(dst->data, local->data, ggml_nbytes(dst));
    int layer = -1;
    if (hook.remote && std::sscanf(dst->name, "ffn_moe_remote-%d", &layer) == 1 &&
        !hook.remote->collect(layer, static_cast<float *>(dst->data), static_cast<size_t>(dst->ne[0]))) {
        hook.store->abort("Expert parallelism: " + hook.remote->error());
    }
}

struct AbortSource {
    const std::atomic_bool *cancelled = nullptr;
    const ExpertStore *store = nullptr;
    const GpuOffload *gpu = nullptr;
};

struct Engine::State {
    // Members are destroyed in reverse order: context and model release expert buffers before the store
    // joins its I/O workers and frees the buffer type those buffers reference.
    // Outlives the context, whose attention keys and values it maps from storage (kv_file_dir).
    std::unique_ptr<KvFile> kv_file;
    std::unique_ptr<ResidentWeights> resident_weights;
    std::unique_ptr<ExpertStore> store;
    // The graph's remote-expert nodes point at it; outlives the context.
    RemoteHook remote_hook;
    // Points at the store (and a running op profile); removed before it.
    NodeHooks hooks;
    // Uses the store's experts; removed before it.
    std::unique_ptr<GpuOffload> gpu;
    bool gpu_vision_flash_attn = false;
    bool vision_flash_attn = true;
    bool reclaim_compute = false; // decode_reclaims_compute
    AbortSource abort;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> meta{nullptr, gguf_free};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> shapes{nullptr, ggml_free};
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<ggml_threadpool, void (*)(ggml_threadpool *)> threadpool{nullptr, nullptr};
    // Smaller pools used while Android allows fewer CPUs, by thread count. GGML's CPU backends keep a pointer to
    // the last pool they ran and pause it when another one is attached, so pools live until the contexts are freed.
    std::vector<std::pair<int, std::unique_ptr<ggml_threadpool, void (*)(ggml_threadpool *)>>> reduced_pools;
    std::unique_ptr<llama_context, decltype(&llama_free)> context{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};
    // Native MTP head of the same model, drafting tokens that the target verifies in one batch.
    std::unique_ptr<llama_context, decltype(&llama_free)> draft{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> draft_batch{nullptr, llama_batch_ext_free};
    Json info;
    int context_size = 0;
    int batch_size = 0;
    // Tokens whose keys, values and recurrent state the context holds after the last request, in position order.
    // Valid only after a text request that completed without cancellation, steering or MTP drafting; the recurrent
    // state cannot be rewound, so a later prompt reuses it only when it starts with all of these tokens.
    std::vector<llama_token> resident;
    bool resident_valid = false;
    int draft_max = 0;
    double draft_p_min = 0;
    size_t n_embd = 0;
    std::vector<float> pending_h, verify_h, draft_h;
    // layer_window: this load runs layers [window_begin, window_end) of n_layer. Without the output head it hands
    // stage_width floats of residual streams per token to the next device instead of computing logits.
    int window_begin = 0, window_end = 0, n_layer = 0;
    bool windowed = false, window_head = true;
    size_t stage_width = 0;
    // Cluster node: the positions this stage's state holds, whether a request is open, and its sampler (head only).
    int stage_past = 0;
    bool stage_open = false, stage_decode = false;
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> stage_sampler{nullptr, llama_sampler_free};
    std::string chat_template;
    // Vision projector (mmproj GGUF). It is loaded only for requests with images and released as soon as they
    // are encoded, so text chats, prompt evaluation and decoding never hold its weights in memory.
    std::string projector_path;
    // A streamed model's expert cache is emptied before the projector loads (images_release_expert_cache), so the
    // app need not keep the encoder's memory free beside the cache.
    bool images_release_cache = false;
    bool weights_on_gpu = false; // gpu_weights
    int image_max_tokens = 0;
    int threads = 0;
    // Persistent pool sized to min(configured threads, allowed CPUs).
    ThreadpoolApi pool_api;
    ggml_threadpool_params pool_params{};
    bool adaptive_threads = false;
    int pool_threads = 0;
    int pool_changes = 0;

    // Spinning workers that outnumber the CPUs Android allows stall one another at every barrier (measured:
    // 0.2 tokens/s with six threads on four cores), so the pool follows the allowed CPU count, never above the
    // configured threads. Called before each graph evaluation; it only rebuilds the pool when the count changes.
    void fit_threads() {
        if (!adaptive_threads) {
            return;
        }
        const int allowed = allowed_cpus();
        const int wanted = allowed > 0 ? std::min(threads, allowed) : threads;
        // Awake I/O threads need CPUs of their own next to the compute threads.
        if (store) {
            store->set_awake_allowed(allowed <= 0 || allowed >= threads + 2);
        }
        if (wanted == pool_threads) {
            return;
        }
        ggml_threadpool *pool = wanted == threads ? threadpool.get() : nullptr;
        for (const auto &[size, reduced] : reduced_pools) {
            if (size == wanted) {
                pool = reduced.get();
            }
        }
        if (!pool) {
            auto params = pool_params;
            params.n_threads = wanted;
            std::unique_ptr<ggml_threadpool, void (*)(ggml_threadpool *)> created{pool_api.create(&params), pool_api.destroy};
            if (!created) {
                return;
            }
            pool = created.get();
            reduced_pools.emplace_back(wanted, std::move(created));
        }
        for (llama_context *target : {context.get(), draft.get()}) {
            if (target) {
                llama_attach_threadpool(target, pool, pool);
                llama_set_n_threads(target, wanted, wanted);
            }
        }
        pool_threads = wanted;
        ++pool_changes;
    }
};

void init_backends() {
    static std::once_flag init;
    std::call_once(init, [] {
        llama_log_set(log_line, nullptr);
        mtmd_helper_log_set(log_line, nullptr);
#ifdef GGML_BACKEND_DL
        load_cpu_backend();
#endif
        llama_backend_init();
    });
}

Engine::Engine() {
    init_backends();
}
Engine::~Engine() = default;
void Engine::prepare() {
    cancelled_.store(false);
}
void Engine::cancel() {
    cancelled_.store(true);
    std::lock_guard lock(pipeline_mutex_);
    if (pipeline_) {
        pipeline_->cancel();
    }
}
void Engine::unload() {
    {
        std::lock_guard lock(pipeline_mutex_);
        pipeline_.reset();
    }
    if (state_ && state_->stage_open && state_->store) {
        state_->store->end_request();
    }
    state_.reset();
}
void Engine::set_remote_experts(std::shared_ptr<RemoteExperts> remote) {
    if (!state_ || !state_->remote_hook.store) {
        throw std::invalid_argument("Expert parallelism needs a load with expert_parallel");
    }
    state_->store->set_remote(remote.get());
    state_->remote_hook.remote = std::move(remote);
}

void Engine::set_pipeline(std::shared_ptr<Pipeline> pipeline) {
    if (pipeline && (!state_ || state_->window_head)) {
        throw std::invalid_argument("Only a load whose layer window ends before the last layer hands batches on");
    }
    std::lock_guard lock(pipeline_mutex_);
    pipeline_ = std::move(pipeline);
}

Json Engine::load(const std::string &path, const Json &options, const Emit &progress) {
    unload();
    const auto start = Clock::now();
    int context_size = integer(options, "context", 2048, 128, 1 << 20);
    const int batch_size = integer(options, "batch", 128, 1, 2048);
    const int threads = integer(options, "threads", 4, 1, 16);
    const int budget = integer(options, "memory_budget_mib", 2048, 768, 16384);
    if (!backend_error.empty()) {
        throw std::runtime_error("CPU backend unavailable: " + backend_error);
    }
    // GGML reads its tiled-GEMM switch once per process, at the first prompt-sized matrix product.
    if (options.contains("tiled_mm")) {
        const char *value = options.at("tiled_mm").get<bool>() ? "1" : "0";
#ifdef _WIN32
        _putenv_s("GGML_CPU_TILED_MM", value);
#else
        setenv("GGML_CPU_TILED_MM", value, 1);
#endif
    }
    const Json row_kernels = set_row_kernels(options.value("row_kernels", Json::array()));
    const bool streaming = options.value("expert_streaming", false);
    // expert_parallel: other devices may compute part of each decoded row's experts (set_remote_experts).
    const bool expert_parallel = options.value("expert_parallel", false);
    if (expert_parallel && !streaming) {
        throw std::invalid_argument("expert_parallel needs expert_streaming");
    }
    const std::string resident_storage = options.value("resident_weights", std::string("default"));
    if (resident_storage != "default" && resident_storage != "anonymous" && resident_storage != "ahwb") {
        throw std::invalid_argument("resident_weights must be default, anonymous or ahwb");
    }
    if (resident_storage != "default" && (!streaming || options.value("gpu", false) ||
        options.value("repack", false) || options.value("mtp", false))) {
        throw std::invalid_argument("Experimental resident weights require streamed CPU decoding without repack or MTP");
    }
#ifndef __ANDROID__
    if (resident_storage == "ahwb") {
        throw std::invalid_argument("Hardware weight buffers require Android");
    }
#endif
    const std::string projector = options.value("mmproj", std::string());
    const int image_max_tokens = integer(options, "image_max_tokens", 1024, 64, 4096);
    if (!projector.empty() && !mtmd_get_cap_from_file(projector.c_str()).inp_vision) {
        throw std::runtime_error("The vision projector cannot be read or has no image encoder");
    }
    const auto size = std::filesystem::file_size(path);
    {
        std::ifstream probe(path, std::ios::binary);
        if (!probe) {
            throw std::runtime_error("Cannot read model; check the file provider's access permissions");
        }
        char magic[4]{};
        probe.read(magic, sizeof(magic));
        if (probe.gcount() != 4 || std::string_view(magic, 4) != "GGUF") {
            throw std::runtime_error("Expected a GGUF weight file");
        }
    }
    auto state = std::make_unique<State>();
    std::unique_ptr<gguf_context, decltype(&gguf_free)> header{nullptr, gguf_free};
    uint64_t resident_bytes = size;
    ExpertOptions expert_options;
    std::unordered_map<std::string, uint64_t> routed_offsets;
    std::vector<std::pair<uint64_t, uint64_t>> routed_ranges;
    // eqt-pack move deallocates a GGUF's routed ranges; reading them would compute with zeroed experts.
    static constexpr const char *moved_experts =
        "This model's experts were moved into an expert pack (eqt-pack move); load it with expert_pack, or restore "
        "the file with eqt-pack unpack";
    uint64_t mapped_bytes = 0; // file-backed tensors, never resident as a whole
    std::vector<std::string> mapped_names;
    const bool gpu = options.value("gpu", false);
    // gpu_weights (a computer's cluster node): the shared weights and activations live on the first GPU device;
    // routed experts stay in the CPU expert store, which reads the routing nodes back from the GPU.
    const bool gpu_weights = options.value("gpu_weights", false);
    ggml_backend_dev_t weights_device = nullptr;
    if (gpu_weights) {
        if (!streaming || gpu || resident_storage != "default" || options.contains("kv_file_dir") ||
            options.value("mtp", false) || options.value("repack", false) || !projector.empty()) {
            throw std::invalid_argument("gpu_weights needs streamed experts, without GPU mode, resident weights, KV on "
                                        "storage, MTP, repacking or images");
        }
        for (size_t i = 0; i < ggml_backend_dev_count() && !weights_device; ++i) {
            if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                weights_device = ggml_backend_dev_get(i);
            }
        }
        if (!weights_device) {
            throw std::runtime_error("gpu_weights: no GPU device (a build without the CUDA backend, or no GPU)");
        }
    }
    uint64_t device_bytes = 0; // gpu_weights: shared weights in GPU memory
    // layer_window (cluster): this load holds decoder layers [begin, end) only; other devices run the rest.
    const bool windowed = options.contains("layer_window") && !options.at("layer_window").is_null();
    const int window_begin = windowed ? integer(options.at("layer_window"), "begin", 0, 0, 4096) : 0;
    const int window_end = windowed ? integer(options.at("layer_window"), "end", -1, -1, 4096) : -1;
    GpuOptions gpu_options;
    gpu_options.min_rows = integer(options, "gpu_min_rows", gpu_options.min_rows, 1, 1 << 20);
    gpu_options.min_expert_rows = integer(options, "gpu_min_expert_rows", gpu_options.min_expert_rows, 1, 1 << 20);
    gpu_options.copy_threads = integer(options, "gpu_copy_threads", gpu_options.copy_threads, 0, 16);
    if (options.contains("gpu_wait")) {
        const std::string wait = options.at("gpu_wait").get<std::string>();
        if (wait != "sleep" && wait != "spin" && wait != "wfe") {
            throw std::invalid_argument("gpu_wait must be sleep, spin or wfe");
        }
        gpu_options.wait = wait == "sleep" ? GpuOptions::Wait::sleep
                           : wait == "spin" ? GpuOptions::Wait::spin
                                            : GpuOptions::Wait::wfe;
    }
    uint64_t largest_weight = 0;
    auto note_weight = [&](const gguf_context *meta) {
        for (int64_t i = 0; i < gguf_get_n_tensors(meta); ++i) {
            // Embeddings are read by row and the output head runs on prompts' last token only: none is staged.
            const char *name = gguf_get_tensor_name(meta, i);
            if (std::strcmp(name, token_embedding) != 0 && std::strcmp(name, ngram_embedding) != 0 &&
                std::strcmp(name, "output.weight") != 0) {
                largest_weight = std::max<uint64_t>(largest_weight, gguf_get_tensor_size(meta, i));
            }
        }
    };
    if (streaming) {
        ggml_context *shapes = nullptr;
        state->meta.reset(gguf_init_from_file(path.c_str(), {/*no_alloc =*/true, /*ctx =*/&shapes}));
        state->shapes.reset(shapes);
        if (!state->meta || !state->shapes) {
            throw std::runtime_error("Cannot parse GGUF metadata");
        }
        const std::regex routed(routed_bank_pattern);
        uint64_t routed_bytes = 0, router_q8_bytes = 0, lookahead_bytes = 0;
        const bool map_embeddings = options.value("map_embeddings", true);
        // Shared weights a layer window leaves to other devices: llama.cpp does not create them (qwen4exp), so they
        // are not resident. Blocks outside the window, and the output head unless the window ends at the last layer.
        uint64_t outside_bytes = 0;
        int64_t trunk_layers = -1;
        if (windowed) {
            const int64_t arch_key = gguf_find_key(state->meta.get(), "general.architecture");
            const std::string arch_name = arch_key >= 0 && gguf_get_kv_type(state->meta.get(), arch_key) == GGUF_TYPE_STRING
                                              ? gguf_get_val_str(state->meta.get(), arch_key) : "";
            trunk_layers = gguf_integer(state->meta.get(), arch_name + ".block_count") -
                           std::max<int64_t>(0, gguf_integer(state->meta.get(), arch_name + ".nextn_predict_layers"));
        }
        const auto window_holds = [&](const char *name) {
            int layer = -1;
            if (std::sscanf(name, "blk.%d.", &layer) == 1) {
                return layer >= window_begin && (window_end < 0 || layer < window_end);
            }
            if (std::strcmp(name, token_embedding) == 0) {
                return window_begin == 0;
            }
            return window_end < 0 || window_end == trunk_layers;
        };
        for (int64_t i = 0; i < gguf_get_n_tensors(state->meta.get()); ++i) {
            const char *name = gguf_get_tensor_name(state->meta.get(), i);
            const uint64_t offset = gguf_get_data_offset(state->meta.get()) + gguf_get_tensor_offset(state->meta.get(), i);
            const size_t length = std::strlen(name), suffix = std::strlen(".ffn_gate_inp.weight");
            if (length > suffix && std::strcmp(name + length - suffix, ".ffn_gate_inp.weight") == 0 &&
                gguf_get_tensor_type(state->meta.get(), i) == GGML_TYPE_F32 && (!windowed || window_holds(name))) {
                const ggml_tensor *router = ggml_get_tensor(state->shapes.get(), name);
                router_q8_bytes += router && router->ne[0] % 32 == 0 ? ggml_row_size(GGML_TYPE_Q8_0, router->ne[0]) * router->ne[1] : 0;
            }
            // gpu_weights: the expert store keeps host copies of the weights its lookahead reads.
            if (gpu_weights && lookahead_weight(name) && (!windowed || window_holds(name))) {
                lookahead_bytes += gguf_get_tensor_size(state->meta.get(), i);
            }
            if (std::regex_search(name, routed)) {
                routed_bytes += gguf_get_tensor_size(state->meta.get(), i);
                routed_offsets[name] = offset;
                routed_ranges.emplace_back(offset, gguf_get_tensor_size(state->meta.get(), i));
            } else if ((map_embeddings && std::strcmp(name, token_embedding) == 0) ||
                       std::strcmp(name, ngram_embedding) == 0) {
                routed_offsets[name] = offset;
                mapped_bytes += gguf_get_tensor_size(state->meta.get(), i);
                mapped_names.emplace_back(name);
            } else if (windowed && !window_holds(name)) {
                outside_bytes += gguf_get_tensor_size(state->meta.get(), i);
            }
        }
        if (!routed_bytes) {
            throw std::runtime_error("expert_streaming requires routed expert banks");
        }
        if (!options.contains("expert_pack") && has_holes(path, routed_ranges)) {
            throw std::runtime_error(moved_experts);
        }
        expert_options.budget_bytes =
            static_cast<uint64_t>(integer(options, "expert_cache_mib", 1024, 1, 16384)) << 20;
        expert_options.io_threads = integer(options, "io_threads", 4, 1, 16);
        expert_options.demand_threads = integer(options, "demand_io_threads", 4, 0, 15);
        expert_options.awake_demand_threads = integer(options, "awake_demand_io_threads", 0, 0, 4);
        expert_options.topk_in_graph = options.value("topk_in_graph", false);
        expert_options.direct_io = options.value("direct_io", false);
        expert_options.prefetch = options.value("prefetch", false);
        expert_options.embedding_lookahead = options.value("embedding_lookahead", false);
        expert_options.prefetch_extra = integer(options, "prefetch_extra", 0, 0, 32);
        expert_options.lookahead_gate = options.value("lookahead_gate", true);
        expert_options.lookahead_late = integer(options, "lookahead_late", 0, 0, 1);
        expert_options.lookahead_late_gate = options.value("lookahead_late_gate", true);
        expert_options.lookahead_threads = integer(options, "lookahead_threads", 1, 1, 4);
        expert_options.lookahead_spin = options.value("lookahead_spin", false);
        expert_options.prefetch_count = integer(options, "prefetch_count", 0, 0, 64);
        expert_options.decode_uses_prompt_allowance = options.value("decode_uses_prompt_allowance", true);
        expert_options.bank_spin_us = integer(options, "bank_spin_us", 20000, 0, 1000000);
        expert_options.speculative_pool = options.value("speculative_pool", false);
        expert_options.lookahead_layers = integer(options, "lookahead_layers", 1, 1, 2);
        expert_options.lookahead2_count = integer(options, "lookahead2_count", 5, 1, 64);
        expert_options.read_priority = options.value("read_priority", false);
        expert_options.prefetch_inflight = integer(options, "prefetch_inflight", 0, 0, 16);
        expert_options.lookahead_router_q8 = options.value("lookahead_router_q8", false);
        expert_options.coalesce_kib = integer(options, "coalesce_kib", 0, 0, 65536);
        expert_options.coalesce_gap = integer(options, "coalesce_gap", 1, 0, 8);
        expert_options.prefill_prefetch_mib = integer(options, "prefill_prefetch_mib", 0, 0, 4096);
        expert_options.prefill_prefetch_min_coverage = options.value("prefill_prefetch_min_coverage", 0.0);
        if (!std::isfinite(expert_options.prefill_prefetch_min_coverage) ||
            expert_options.prefill_prefetch_min_coverage < 0 || expert_options.prefill_prefetch_min_coverage > 1) {
            throw std::invalid_argument("prefill_prefetch_min_coverage must be in [0, 1]");
        }
        expert_options.slots = options.value("expert_slots", true);
        expert_options.overlap_reads = options.value("overlap_reads", true);
        expert_options.pack_path = options.value("expert_pack", std::string());
        expert_options.layer_window = windowed;
        expert_options.pack_split = integer(options, "expert_pack_split", 1, 1, 4);
        expert_options.trace_path = options.value("expert_trace", std::string());
        expert_options.oracle_path = options.value("diagnostic_oracle_routes", std::string());
        expert_options.oracle_layers = integer(options, "diagnostic_oracle_layers", 2, 1, 2);
        if (options.contains("expert_layer_weights")) {
            expert_options.layer_weights = options.at("expert_layer_weights").get<std::vector<double>>();
        }
        resident_bytes = size - routed_bytes - mapped_bytes - outside_bytes + expert_options.budget_bytes +
                         (static_cast<uint64_t>(expert_options.prefill_prefetch_mib) << 20);
        if (gpu_weights) {
            device_bytes = size - routed_bytes - mapped_bytes - outside_bytes;
            resident_bytes = resident_bytes - device_bytes + lookahead_bytes;
        }
        // The lookahead's Q8_0 router copies stay resident beside the F32 routers the graph uses.
        resident_bytes += expert_options.prefetch && expert_options.lookahead_router_q8 ? router_q8_bytes : 0;
    } else if (options.contains("expert_cache_mib") || options.contains("expert_pack") || options.value("prefetch", false) ||
               options.contains("diagnostic_oracle_routes")) {
        throw std::invalid_argument("Expert cache options require expert_streaming=true");
    }
    // The context is bounded by the model's trained context, not by an engine constant; its KV cache counts
    // toward admission.
    if (!streaming) {
        header.reset(gguf_init_from_file(path.c_str(), {/*no_alloc =*/true, /*ctx =*/nullptr}));
        if (!header) {
            throw std::runtime_error("Cannot parse GGUF metadata");
        }
        const std::regex routed(routed_bank_pattern);
        for (int64_t i = 0; i < gguf_get_n_tensors(header.get()); ++i) {
            if (std::regex_search(gguf_get_tensor_name(header.get(), i), routed)) {
                routed_ranges.emplace_back(gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), i),
                                           gguf_get_tensor_size(header.get(), i));
            }
        }
        if (has_holes(path, routed_ranges)) {
            throw std::runtime_error(moved_experts);
        }
    }
    const ContextCost context_cost_estimate = context_cost(streaming ? state->meta.get() : header.get());
    if (gpu) {
        // Staging for one operation at a time; the GPU never holds a copy of the model.
        const gguf_context *meta = streaming ? state->meta.get() : header.get();
        note_weight(meta);
        const int64_t arch_key = gguf_find_key(meta, "general.architecture");
        const std::string arch_name =
            arch_key >= 0 && gguf_get_kv_type(meta, arch_key) == GGUF_TYPE_STRING ? gguf_get_val_str(meta, arch_key) : "";
        // The offload's node selection is measured on qwen35moe graphs (DeltaNet conv concatenations of 8192
        // channels); qwen4exp's sparse-attention and PLE nodes have not been checked on the GPU.
        if (arch_name == "qwen4exp") {
            throw std::runtime_error("GPU mode is not verified for qwen4exp models; load them on the CPU");
        }
        auto value = [&](const char *suffix, int64_t fallback) {
            const int64_t found = arch_name.empty() ? -1 : gguf_integer(meta, arch_name + suffix);
            return found > 0 ? found : fallback;
        };
        resident_bytes += GpuOffload::staging_estimate(largest_weight, batch_size, value(".embedding_length", 4096),
                                                       static_cast<int>(value(".expert_used_count", 1)));
    }
    header.reset();
    // context_up_to_trained: a request for more than the model was trained on gets its trained context (the app's
    // "Max" and "Auto" sizes for files whose trained context it cannot know before loading).
    if (context_cost_estimate.trained > 0 && context_size > context_cost_estimate.trained) {
        if (!options.value("context_up_to_trained", false)) {
            throw std::invalid_argument("context exceeds the model's trained context of " +
                                        std::to_string(context_cost_estimate.trained) + " tokens");
        }
        context_size = static_cast<int>(context_cost_estimate.trained);
    }
    // kv_file_dir keeps the attention keys and values on storage: memory holds the rest (a sparse-attention index) and
    // the pages attention reads, at most a selection of every attention layer; the storage holds them all.
    const bool kv_on_storage = options.contains("kv_file_dir");
    const uint64_t attention_bytes = static_cast<uint64_t>(context_size) * context_cost_estimate.attention_bytes_per_token;
    uint64_t kv_bytes = static_cast<uint64_t>(context_size) * context_cost_estimate.kv_bytes_per_token;
    if (kv_on_storage) {
        constexpr uint64_t page_allowance = 128ull << 20;
        kv_bytes = kv_bytes - attention_bytes + std::min(attention_bytes, page_allowance);
    }
    resident_bytes += kv_bytes;
    if (weights_device) {
        size_t device_free = 0, device_total = 0;
        ggml_backend_dev_memory(weights_device, &device_free, &device_total);
        // CUDA's context and the graph's compute buffers come on top of the weights.
        constexpr uint64_t device_reserve = 768ull << 20;
        if (device_bytes + device_reserve > device_free) {
            throw std::runtime_error("Shared weights need " + std::to_string((device_bytes + device_reserve) >> 20) +
                                     " MiB of GPU memory with the compute reserve; " + ggml_backend_dev_description(weights_device) +
                                     " has " + std::to_string(device_free >> 20) + " MiB free");
        }
    }
    // Admission is conservative, not an allocator-enforced RSS limit.
    if (resident_bytes > static_cast<uint64_t>(budget - 512) * 1024 * 1024) {
        throw std::runtime_error(streaming ? "Shared weights, expert cache and KV cache exceed the admission budget "
                                             "(512 MiB reserved)"
                                           : "Model and KV cache exceed the resident admission budget (512 MiB "
                                             "reserved); enable expert_streaming for routed MoE models");
    }
    struct Progress {
        std::atomic_bool &cancelled;
        const Emit &emit;
        int last = -1;
    } progress_state{cancelled_, progress};
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    // The model and its contexts use the CPU backend only, also after a GPU-mode load registered the Vulkan
    // backend in this process; the GPU path computes products through the CPU backend's hook instead.
    static ggml_backend_dev_t no_devices[] = {nullptr};
    model_params.devices = no_devices;
    // gpu_weights: every layer on the device, except what the overrides below keep in the expert store.
    ggml_backend_dev_t weight_devices[] = {weights_device, nullptr};
    if (weights_device) {
        model_params.devices = weight_devices;
        model_params.n_gpu_layers = 999;
        state->weights_on_gpu = true;
    }
    model_params.load_mode = options.value("mmap", true) ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    model_params.lazy_mode = LLAMA_LAZY_MODE_OFF;
    const bool mtp = options.value("mtp", false);
    const int draft_max = integer(options, "draft_max", 2, 1, 8);
    const double draft_p_min = options.value("draft_p_min", 0.0);
    if (!std::isfinite(draft_p_min) || draft_p_min < 0 || draft_p_min > 1) {
        throw std::invalid_argument("draft_p_min must be in [0, 1]");
    }
    model_params.load_mtp = mtp;
    // GGML weight repacking (interleaved blocks for dotprod/i8mm GEMV) applies to resident tensors only;
    // routed banks keep the GGUF layout of the expert store.
    const bool repack = options.value("repack", false);
    model_params.use_extra_bufts = repack;
    if (windowed && (mtp || gpu || !projector.empty() || repack)) {
        throw std::invalid_argument("A layer window decodes text on the CPU only: no MTP, GPU mode, images or repacking");
    }
    model_params.layer_begin = window_begin;
    model_params.layer_end = window_end;
    model_params.progress_callback_user_data = &progress_state;
    model_params.progress_callback = [](float value, void *opaque) {
        auto &p = *static_cast<Progress *>(opaque);
        const int percent = static_cast<int>(value * 100);
        if (p.emit && percent != p.last) {
            p.last = percent;
            p.emit(std::to_string(percent));
        }
        return !p.cancelled.load();
    };
    if (streaming) {
        state->store = std::make_unique<ExpertStore>(path, expert_options, cancelled_);
        if (resident_storage != "default") {
            state->resident_weights = std::make_unique<ResidentWeights>(resident_storage == "ahwb"
                ? WeightStorage::hardware_buffer : WeightStorage::anonymous);
        }
        state->store->set_source_offsets(std::move(routed_offsets));
        std::string mapped_pattern;
        for (const auto &name : mapped_names) {
            mapped_pattern += (mapped_pattern.empty() ? "^(" : "|") + std::regex_replace(name, std::regex("\\."), "\\.");
        }
        if (!mapped_pattern.empty()) {
            mapped_pattern += ")$";
        }
        std::vector<llama_model_tensor_buft_override> overrides{{routed_bank_pattern, state->store->buffer_type()}};
        if (!mapped_pattern.empty()) {
            overrides.push_back({mapped_pattern.c_str(), state->store->mapped_buffer_type()});
        }
        if (state->resident_weights) {
            overrides.push_back({".*", state->resident_weights->buffer_type()});
        }
        overrides.push_back({nullptr, nullptr});
        // Metadata mode: no file mapping and no MAP_POPULATE of the 20+ GB artifact.
        model_params.load_mode = LLAMA_LOAD_MODE_NONE;
        model_params.tensor_buft_overrides = overrides.data();
        TensorLoader loader{state->meta.get(),  state->shapes.get(), std::ifstream(path, std::ios::binary),
                            state->store.get(), cancelled_,          progress};
        loader.total = resident_bytes + device_bytes - expert_options.budget_bytes;
        loader.resident_weights = state->resident_weights.get();
        if (!loader.file) {
            throw std::runtime_error("Cannot read model; check the file provider's access permissions");
        }
        state->model.reset(
            llama_model_init_from_user(state->meta.get(), &TensorLoader::set, &loader, model_params));
        if (state->resident_weights && !state->resident_weights->error().empty()) {
            throw std::runtime_error(state->resident_weights->error());
        }
        if (cancelled_) {
            throw std::runtime_error("Loading cancelled");
        }
        if (!loader.error.empty()) {
            throw std::runtime_error(loader.error);
        }
    } else {
        state->model.reset(llama_model_load_from_file(path.c_str(), model_params));
    }
    if (!state->model) {
        throw std::runtime_error(cancelled_ ? "Loading cancelled" : "GGUF load failed; see native log");
    }
    const auto arch = metadata(state->model.get(), "general.architecture");
    if (arch != "qwen3" && arch != "qwen35" && arch != "qwen35moe" && arch != "qwen4exp") {
        throw std::runtime_error("Unsupported architecture: " + arch + "; expected Qwen3/Qwen3.5/Qwen3.8 family");
    }
    if (cancelled_) {
        throw std::runtime_error("Loading cancelled");
    }
    if (state->store) {
        const auto used = metadata(state->model.get(), (arch + ".expert_used_count").c_str());
        const auto epsilon =
            metadata(state->model.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str());
        state->store->finalize(used.empty() ? 0 : std::stoi(used),
                               epsilon.empty() ? 1e-6f : std::stof(epsilon));
        // gpu_weights: GPU memory left after the shared weights holds slots for routed experts, which single-token
        // batches compute on the GPU. The context's compute buffers (490 MiB at batch 512 on qwen4exp, measured)
        // and a margin stay free.
        if (weights_device && options.value("gpu_expert_slots", true)) {
            size_t device_free = 0, device_total = 0;
            ggml_backend_dev_memory(weights_device, &device_free, &device_total);
            const uint64_t keep = static_cast<uint64_t>(integer(options, "gpu_keep_mib", 1024, 256, 16384)) << 20;
            if (device_free > keep) {
                for (const auto &[bank, slots] :
                     state->store->create_gpu_slots(ggml_backend_dev_buffer_type(weights_device), device_free - keep)) {
                    if (!llama_model_set_expert_slots(state->model.get(), bank, slots)) {
                        throw std::runtime_error("The model rejected a GPU expert slot bank");
                    }
                }
            }
        }
    }
    auto params = llama_context_default_params();
    params.n_ctx = context_size;
    params.n_batch = batch_size;
    params.n_ubatch = batch_size;
    params.n_seq_max = 1;
    params.n_threads = threads;
    params.n_threads_batch = threads;
    // Without op_offload the routed products stay where their weights are, in the expert store: GGML would otherwise
    // copy whole banks to the GPU for prompt batches. The KV cache and recurrent states stay in memory with
    // gpu_weights too: decoding then keeps the CPU's in-place state copy, measured faster on the RTX 3060 laptop
    // (2.8 against 2.4-2.5 tok/s with the states on the GPU).
    params.offload_kqv = false;
    params.op_offload = false;
    params.no_perf = false;
    if (gpu) {
        state->gpu = std::make_unique<GpuOffload>(gpu_options, state->store.get());
        state->gpu_vision_flash_attn = options.value("gpu_vision_flash_attn", false);
    }
    // CPU encoder: flash attention by default (llama.cpp's own default once its warmup resolves "auto"); off, a
    // 1,024-token image needs about 1 GiB more and runs slower (D038).
    state->vision_flash_attn = options.value("vision_flash_attn", true);
    state->abort = {&cancelled_, state->store.get(), state->gpu.get()};
    params.abort_callback = [](void *opaque) {
        const auto *abort = static_cast<const AbortSource *>(opaque);
        return abort->cancelled->load() || (abort->store && abort->store->aborted()) ||
               (abort->gpu && abort->gpu->failed());
    };
    params.abort_callback_data = &state->abort;
    if (mtp) {
        if (llama_model_n_layer_nextn(state->model.get()) <= 0) {
            throw std::runtime_error("Model has no MTP (nextn) layer; use an artifact that includes it");
        }
        // Recurrent-state snapshots let the target roll back rejected draft positions without re-evaluation.
        params.n_rs_seq = static_cast<uint32_t>(draft_max + 1);
    } else {
        // The same snapshots without a draft head, for verify_replay.
        params.n_rs_seq = static_cast<uint32_t>(integer(options, "rollback_slots", 0, 0, 8));
    }
    if (expert_parallel) {
        if (arch != "qwen4exp") {
            throw std::runtime_error("expert_parallel is implemented for qwen4exp models");
        }
        state->remote_hook.store = state->store.get();
        llama_model_set_moe_remote(state->model.get(), &add_remote_experts, &state->remote_hook);
    }
    if (state->store) {
        params.cb_eval = &ExpertStore::observe;
        params.cb_eval_user_data = state->store.get();
        // The CPU backend's node hook never sees a top-k computed on the GPU.
        if (!state->gpu && !weights_device && expert_options.topk_in_graph && state->hooks.available()) {
            state->hooks.store = state->store.get();
            state->hooks.update();
            state->store->enable_topk_in_graph();
        }
    }
    if (kv_on_storage) {
        state->kv_file = std::make_unique<KvFile>(options.at("kv_file_dir").get<std::string>());
        // Only the attention cache (tag ""); an indexer ("idx_") is scored over every cell each token and stays in memory.
        llama_set_kv_buft_override([](const char *tag, int32_t, void *user) -> ggml_backend_buffer_type_t {
            return tag && tag[0] == '\0' ? static_cast<KvFile *>(user)->buffer_type() : nullptr;
        }, state->kv_file.get());
    }
    state->context.reset(llama_init_from_model(state->model.get(), params));
    llama_set_kv_buft_override(nullptr, nullptr);
    if (!state->context) {
        if (kv_on_storage && !state->kv_file->error().empty()) {
            throw std::runtime_error("Context allocation failed: " + state->kv_file->error());
        }
        throw std::runtime_error("Context allocation failed; lower context or memory pressure");
    }
    Json pool_info = {{"persistent", false}};
    if (options.value("threadpool", true)) {
        const auto api = threadpool_api();
        if (!api.create || !api.destroy) {
            throw std::runtime_error("CPU backend does not export a threadpool");
        }
        auto pool_params = ggml_threadpool_params_default(threads);
        pool_params.poll = static_cast<uint32_t>(integer(options, "poll", 50, 0, 100));
        const std::string mask = options.value("cpu_mask", std::string());
        if (!mask.empty()) {
            // Hex CPU-id bitmask; all workers share the mask (strict_cpu=false) and the OS places them.
            const unsigned long long bits = std::stoull(mask, nullptr, 16);
            if (!bits) {
                throw std::invalid_argument("cpu_mask selects no CPU");
            }
            for (int cpu = 0; cpu < 64; ++cpu) {
                pool_params.cpumask[cpu] = (bits >> cpu) & 1;
            }
        }
        state->threadpool = {api.create(&pool_params), api.destroy};
        if (!state->threadpool) {
            throw std::runtime_error("Threadpool creation failed");
        }
        llama_attach_threadpool(state->context.get(), state->threadpool.get(), state->threadpool.get());
        state->pool_api = api;
        state->pool_params = pool_params;
        state->pool_threads = threads;
        state->adaptive_threads = mask.empty() && options.value("adaptive_threads", true);
        pool_info = {{"persistent", true},
                     {"adaptive", state->adaptive_threads},
                     {"poll", pool_params.poll},
                     {"cpu_mask", mask.empty() ? Json(nullptr) : Json(mask)}};
    }
    if (mtp) {
        auto draft_params = params;
        draft_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        draft_params.n_rs_seq = 0;
        state->draft.reset(llama_init_from_model(state->model.get(), draft_params));
        if (!state->draft) {
            throw std::runtime_error("MTP draft context allocation failed");
        }
        if (state->threadpool) {
            llama_attach_threadpool(state->draft.get(), state->threadpool.get(), state->threadpool.get());
        }
        // The target exports its next-token hidden state for every row; the head pairs it with the next token.
        llama_set_embeddings_nextn(state->context.get(), true, false);
        llama_set_embeddings_nextn(state->draft.get(), true, true);
        state->draft_batch.reset(llama_batch_ext_init(state->draft.get()));
        state->draft_max = draft_max;
        state->draft_p_min = draft_p_min;
        state->n_embd = static_cast<size_t>(llama_model_n_embd_out(state->model.get()));
        state->pending_h.assign(state->n_embd, 0.0f);
        state->draft_h.assign(state->n_embd, 0.0f);
        if (!state->draft_batch) {
            throw std::runtime_error("MTP batch allocation failed");
        }
    }
    state->n_layer = llama_model_n_layer(state->model.get());
    state->windowed = windowed;
    state->window_begin = window_begin;
    state->window_end = window_end < 0 ? state->n_layer : window_end;
    state->window_head = state->window_end == state->n_layer;
    state->stage_width = static_cast<size_t>(llama_model_n_embd_out(state->model.get()));
    if (!state->window_head) {
        // every row's residual streams go to the next device; nothing here computes logits
        llama_set_embeddings_nextn(state->context.get(), true, false);
    }
    state->batch.reset(llama_batch_ext_init(state->context.get()));
    if (!state->batch) {
        throw std::runtime_error("Batch allocation failed");
    }
    state->context_size = static_cast<int>(llama_n_ctx(state->context.get()));
    state->reclaim_compute = state->store && options.value("decode_reclaims_compute", false);
    state->batch_size = batch_size;
    const auto *tmpl = llama_model_chat_template(state->model.get(), nullptr);
    if (!tmpl) {
        throw std::runtime_error("Missing model chat template");
    }
    state->chat_template = tmpl;
    state->projector_path = projector;
    state->images_release_cache = state->store && !projector.empty() && options.value("images_release_expert_cache", false);
    state->image_max_tokens = image_max_tokens;
    state->threads = threads;
    if (state->gpu) {
        state->gpu->install();
    }
    state->info = {{"backend", state->gpu ? "cpu+vulkan" : "cpu"},
                   {"gpu", state->gpu ? state->gpu->configuration() : Json(nullptr)},
                   {"architecture", arch},
                   {"model_file_bytes", size},
                   {"model_tensor_bytes", llama_model_size(state->model.get())},
                   {"file_type", metadata(state->model.get(), "general.file_type")},
                   {"context", state->context_size},
                   {"tiled_mm", options.contains("tiled_mm") ? options.at("tiled_mm") : Json(nullptr)},
                   {"row_kernels", row_kernels},
                   {"rollback_slots", llama_n_rs_seq(state->context.get())},
                   {"trained_context", context_cost_estimate.trained > 0 ? Json(context_cost_estimate.trained) : Json(nullptr)},
                   {"kv_on_storage", state->kv_file ? Json{{"directory", state->kv_file->directory()},
                                                           {"reserved_bytes", state->kv_file->reserved_bytes()}}
                                                     : Json(nullptr)},
                   {"kv_bytes_per_token_estimate", context_cost_estimate.kv_bytes_per_token
                                                       ? Json(context_cost_estimate.kv_bytes_per_token) : Json(nullptr)},
                   {"batch", batch_size},
                   {"threads", threads},
                   {"memory_budget_mib", budget},
                   {"memory_budget_kind", "admission_only"},
                   {"mmap", options.value("mmap", true)},
                   {"mapped_tensor_bytes", mapped_bytes},
                   {"expert_cache_bytes",
                    state->store ? state->store->configuration()["effective_budget_bytes"] : Json(nullptr)},
                   {"expert_streaming", state->store ? state->store->configuration() : Json(nullptr)},
                   {"resident_weights", state->resident_weights ? state->resident_weights->statistics(false) : Json(nullptr)},
                   {"threadpool", pool_info},
                   {"expert_parallel", expert_parallel ? Json{{"weights_scale", [&] {
                                                                 const auto scale = metadata(state->model.get(), "qwen4exp.expert_weights_scale");
                                                                 return scale.empty() ? 0.0 : std::stod(scale);
                                                             }()}}
                                                       : Json(nullptr)},
                   {"gpu_weights", weights_device ? Json{{"device", ggml_backend_dev_description(weights_device)},
                                                         {"device_bytes", device_bytes},
                                                         {"expert_slots_per_layer", state->store->gpu_slots()},
                                                         {"lookahead_host_copy_bytes", state->store->host_copy_bytes()}}
                                                  : Json(nullptr)},
                   {"cpu_variant", cpu_variant},
                   {"cpu_features", features_json(cpu_features())},
                   {"mtp", mtp},
                   {"repack", repack},
                   {"speculative", mtp ? Json{{"type", "mtp_self_draft"}, {"draft_max", draft_max},
                                              {"draft_p_min", draft_p_min}, {"sampling", "greedy only"}}
                                       : Json(nullptr)},
                   {"steering", false},
                   // Every accepted architecture applies the control-vector adapter to its block outputs (qwen4exp to
                   // each hyper-connection stream, patch 0004); a layer window holds only some of those blocks.
                   {"steering_supported", !windowed},
                   {"layer_window", windowed ? Json{{"begin", state->window_begin},
                                                    {"end", state->window_end},
                                                    {"layers", state->n_layer},
                                                    {"output_head", state->window_head},
                                                    {"stream_floats", state->stage_width}}
                                             : Json(nullptr)},
                   // Qwen-style templates switch reasoning with this variable; others have no thinking mode.
                   {"thinking_supported", state->chat_template.find("enable_thinking") != std::string::npos},
                   {"model_sha256", options.value("model_sha256", Json(nullptr))},
                   {"embedding_size", llama_model_n_embd(state->model.get())},
                   {"decoder_blocks", llama_model_n_layer(state->model.get())},
                   {"architecture", metadata(state->model.get(), "general.architecture")},
                   {"vision", projector.empty() ? Json(nullptr)
                                                : Json{{"projector_bytes", std::filesystem::file_size(projector)},
                                                       {"image_max_tokens", image_max_tokens},
                                                       {"residency", "per_request"},
                                                       {"releases_expert_cache", state->images_release_cache},
                                                       {"flash_attn", state->gpu ? state->gpu_vision_flash_attn
                                                                                 : state->vision_flash_attn}}},
                   {"load_ms", milliseconds(start)},
                   {"eqt_revision", EQT_REV},
                   {"compiler", EQT_COMPILER},
                   {"llama_revision", "6c59c40076c00eab49754dc955d7652d93f9e125"},
                   {"system_info", llama_print_system_info()},
                   {"memory_after_load", process_memory()}};
    state_ = std::move(state);
    return state_->info;
}

Json Engine::generate(const Json &request, const Emit &emit) {
    if (!state_) {
        throw std::runtime_error("Load a model first");
    }
    auto &s = *state_;
    // A coordinator evaluates every batch in its layer window, then the other devices' stages (set_pipeline).
    std::shared_ptr<Pipeline> pipeline;
    {
        std::lock_guard lock(pipeline_mutex_);
        pipeline = pipeline_;
    }
    if (!s.window_head && !pipeline) {
        throw std::runtime_error("This load holds only part of the model's layers and its cluster is not connected");
    }
    const auto start = Clock::now();
    const auto memory_before = process_memory();
    const int pool_changes_before = s.pool_changes;
    const ChatInput input = chat_input(request.at("messages"));
    const bool has_media = !input.images.empty();
    if (has_media && s.projector_path.empty()) {
        throw std::invalid_argument("This model was loaded without image support");
    }
    // Decoding stops at max_tokens or when the context window is full ("context"), whichever comes first. The
    // prompt must leave output_reserve tokens of room (all of max_tokens unless set), or the request is refused
    // with ContextOverflowError before anything is evaluated.
    const int maximum = integer(request, "max_tokens", 128, 1, 1 << 20);
    const int reserve = std::min(maximum, integer(request, "output_reserve", maximum, 1, 1 << 20));
    std::optional<SessionRequest> session;
    if (request.contains("session")) {
        const auto &value = request.at("session");
        session = SessionRequest{value.at("path").get<std::string>(), value.value("restore", true), value.value("save", true),
                                 value.value("force", false)};
        if (session->path.empty()) {
            throw std::invalid_argument("session.path must name a file");
        }
    }
    Json session_info = nullptr;
    const int seed = integer(request, "seed", 42, 0, 2147483647);
    const double temperature = request.value("temperature", 0.0);
    if (!std::isfinite(temperature) || temperature < 0 || temperature > 2) {
        throw std::invalid_argument("temperature must be in [0, 2]");
    }
    const bool thinking = request.value("thinking", false);
    if (thinking && !s.info.value("thinking_supported", false)) {
        throw std::invalid_argument("This model's chat template has no thinking mode");
    }
    const bool ignore_eos = request.value("ignore_eos", false);
    const auto *vocab = llama_model_get_vocab(s.model.get());
    // Teacher-forced verification without a draft head. Correct proposals follow the reference; the first wrong
    // proposal uses a later reference token. This measures the verifier's cost, not a working speculative decoder.
    std::vector<llama_token> replay;
    double replay_acceptance = 0;
    int replay_draft_max = 1;
    if (request.contains("verify_replay")) {
        const Json &value = request.at("verify_replay");
        replay = value.at("tokens").get<std::vector<llama_token>>();
        replay_acceptance = value.value("acceptance", 0.65);
        replay_draft_max = integer(value, "draft_max", 1, 1, 7);
        if (replay.size() < 2 || !(replay_acceptance >= 0 && replay_acceptance <= 1)) {
            throw std::invalid_argument("verify_replay needs at least two reference tokens and acceptance in [0, 1]");
        }
        for (const llama_token token : replay) {
            if (token < 0 || token >= llama_vocab_n_tokens(vocab)) {
                throw std::invalid_argument("verify_replay token outside the vocabulary");
            }
        }
        if (temperature != 0 || s.draft || !input.images.empty()) {
            throw std::invalid_argument("verify_replay is greedy, text-only and needs a load without mtp");
        }
        if (s.batch_size < replay_draft_max + 1 || llama_n_rs_seq(s.context.get()) < static_cast<uint32_t>(replay_draft_max + 1)) {
            throw std::invalid_argument("verify_replay needs batch and rollback_slots of at least draft_max + 1");
        }
    }
    const int lookup_max = integer(request, "prompt_lookup", 0, 0, 7);
    const bool hash_logits = request.value("diagnostic_logits_hash", false);
    if ((hash_logits || (s.store && s.store->diagnostic_oracle())) &&
        (temperature != 0 || s.draft || has_media || !replay.empty() || lookup_max > 0 || session ||
         request.contains("steering"))) {
        throw std::invalid_argument("Diagnostic routes/logit hashes require plain greedy text decoding without sessions or steering");
    }
    // Teacher forcing for quality comparisons: the answer is this text's tokens instead of sampled ones, and every
    // pre-sampling logit vector can be written (F32, one vocabulary-sized row per answer position).
    std::vector<llama_token> forced;
    if (request.contains("forced_text")) {
        const auto forced_text = request.at("forced_text").get<std::string>();
        const int size = -llama_tokenize(vocab, forced_text.data(), static_cast<int>(forced_text.size()), nullptr, 0, false, false);
        if (size <= 0 || size > maximum) {
            throw std::invalid_argument("forced_text must give 1..max_tokens tokens");
        }
        forced.resize(size);
        if (llama_tokenize(vocab, forced_text.data(), static_cast<int>(forced_text.size()), forced.data(), size, false, false) != size) {
            throw std::runtime_error("Tokenization failed");
        }
    }
    const std::string logits_path = request.value("diagnostic_logits_path", std::string());
    if ((!forced.empty() || !logits_path.empty()) &&
        (temperature != 0 || s.draft || has_media || !replay.empty() || lookup_max > 0 || request.contains("steering"))) {
        throw std::invalid_argument("forced_text and diagnostic_logits_path need plain greedy text decoding without steering");
    }
    int routing_keep = 0, routing_max_rank = 0;
    if (request.contains("cache_routing") && !request.at("cache_routing").is_null()) {
        const Json &value = request.at("cache_routing");
        if (!s.store || s.weights_on_gpu) {
            throw std::invalid_argument("cache_routing needs expert streaming on the CPU (not gpu_weights)");
        }
        if (s.draft || !replay.empty() || lookup_max > 0) {
            throw std::invalid_argument("cache_routing applies to plain single-token decoding only");
        }
        routing_keep = integer(value, "keep", 2, 0, ExpertStore::max_cache_routing_rank);
        routing_max_rank = integer(value, "max_rank", 0, 0, ExpertStore::max_cache_routing_rank);
        if (routing_max_rank == 0) {
            throw std::invalid_argument("cache_routing needs max_rank");
        }
        s.store->set_cache_routing(routing_keep, routing_max_rank); // validates against the model's top-k
    }
    // Native routing again after this request, also when it throws.
    struct RoutingReset {
        ExpertStore *store;
        ~RoutingReset() {
            if (store) {
                store->set_cache_routing(0, 0);
            }
        }
    } routing_reset{routing_max_rank > 0 ? s.store.get() : nullptr};
    if (lookup_max > 0) {
        if (temperature != 0 || s.draft || !input.images.empty() || !replay.empty() || request.contains("steering")) {
            throw std::invalid_argument("prompt_lookup is greedy, text-only, without mtp, steering or verify_replay");
        }
        if (s.batch_size < lookup_max + 1 || llama_n_rs_seq(s.context.get()) < static_cast<uint32_t>(lookup_max + 1)) {
            throw std::invalid_argument("prompt_lookup needs batch and rollback_slots of at least prompt_lookup + 1");
        }
    }
    // The stages after this window see residual streams, token IDs and positions only: no image embeddings, saved
    // states, adapters, multi-row verification or logits on this device.
    if (pipeline && (has_media || s.draft || !replay.empty() || lookup_max > 0 || session || !forced.empty() ||
                     !logits_path.empty() || routing_max_rank > 0 || request.value("capture_logits", false) ||
                     (request.contains("steering") && !request.at("steering").is_null()))) {
        throw std::invalid_argument("A cluster decodes text only: no images, saved sessions, steering, prompt lookup, "
                                    "verification replay, forced text, logit capture or cache routing");
    }
    const auto prompt = render_chat(s.chat_template, input.messages, thinking,
                                    piece(vocab, llama_vocab_bos(vocab)), piece(vocab, llama_vocab_eos(vocab)));
    // A text prompt is one token sequence. With images, mtmd splits it into text and image chunks; an image
    // fills its token count of KV cells but advances M-RoPE positions by its own n_pos, so `positions` (the next
    // free position) differs from `count` (cells used).
    std::vector<llama_token> tokens;
    MediaContext media{nullptr, mtmd_free};
    MediaChunks chunks{nullptr, mtmd_input_chunks_free};
    int count = 0;
    llama_pos positions = 0;
    double media_load_ms = 0;
    Json cache_released = nullptr;
    if (request.value("diagnostic_release_expert_cache", false)) {
        // Every request then starts from an empty cache: comparisons of routing policies on one load.
        if (!s.store) {
            throw std::invalid_argument("diagnostic_release_expert_cache needs expert streaming");
        }
        cache_released = s.store->release_cache();
    }
    if (!has_media) {
        count = -llama_tokenize(vocab, prompt.data(), static_cast<int>(prompt.size()), nullptr, 0, true, true);
        if (count > 0 && count + reserve <= s.context_size) {
            tokens.resize(count);
            if (llama_tokenize(vocab, prompt.data(), static_cast<int>(prompt.size()), tokens.data(), count, true,
                               true) != count) {
                throw std::runtime_error("Tokenization failed");
            }
        }
        positions = count;
    } else {
        const auto media_start = Clock::now();
        auto media_params = mtmd_context_params_default();
        media_params.use_gpu = s.gpu != nullptr;
        if (s.gpu && !s.gpu_vision_flash_attn) {
            // Without matrix cores the Vulkan flash-attention shader is the slow path on mobile GPUs (measured on
            // the Xclipse 940 for the decoder); the encoder then uses plain matrix products for attention.
            media_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        } else if (!s.gpu) {
            // Without a warmup mtmd never resolves "auto", and the encoder then holds every head's whole attention
            // matrix: 16 x n_patches^2 floats, about 1 GiB at 4,096 patches (a 1,024-token image), and as much again
            // for its softmax. Flash attention works on tiles of it.
            media_params.flash_attn_type = s.vision_flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        }
        media_params.print_timings = false;
        // The encoder spins at barriers like the decoder; it uses at most the CPUs Android allows right now.
        const int allowed = allowed_cpus();
        media_params.n_threads = allowed > 0 ? std::min(s.threads, allowed) : s.threads;
        media_params.warmup = false;
        media_params.image_max_tokens = s.image_max_tokens;
        // The cached experts give their memory to the projector and its encoder buffers. Exact: the prompt reads its
        // experts again, and an image prompt reads most of every layer's experts in any case.
        if (s.images_release_cache) {
            cache_released = s.store->release_cache();
        }
        media.reset(mtmd_init_from_file(s.projector_path.c_str(), s.model.get(), media_params));
        if (!media) {
            throw std::runtime_error("Cannot load the vision projector; see native log");
        }
        std::vector<std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)>> bitmaps;
        std::vector<const mtmd_bitmap *> views;
        for (const auto &path : input.images) {
            const auto wrapper =
                mtmd_helper_bitmap_init_from_file(media.get(), path.c_str(), false, mtmd_helper_init_opt_default());
            if (wrapper.video_ctx) {
                mtmd_helper_video_free(wrapper.video_ctx);
            }
            bitmaps.emplace_back(wrapper.bitmap, mtmd_bitmap_free);
            if (!wrapper.bitmap || mtmd_bitmap_is_audio(wrapper.bitmap)) {
                throw std::invalid_argument("Cannot decode image " + std::filesystem::path(path).filename().string());
            }
            views.push_back(wrapper.bitmap);
        }
        chunks.reset(mtmd_input_chunks_init());
        const mtmd_input_text text{prompt.c_str(), prompt.size(), true, true};
        if (mtmd_tokenize(media.get(), chunks.get(), &text, views.data(), views.size()) != 0) {
            throw std::runtime_error("Cannot tokenize the prompt with its images");
        }
        const size_t chunk_count = mtmd_input_chunks_size(chunks.get());
        if (!chunk_count ||
            mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks.get(), chunk_count - 1)) != MTMD_INPUT_CHUNK_TYPE_TEXT) {
            throw std::runtime_error("The prompt must end with text after its images");
        }
        count = static_cast<int>(mtmd_helper_get_n_tokens(chunks.get()));
        positions = mtmd_helper_get_n_pos(chunks.get());
        media_load_ms = milliseconds(media_start);
    }
    if (count <= 0) {
        throw std::invalid_argument("The prompt contains no tokens");
    }
    if (count + reserve > s.context_size) {
        throw ContextOverflowError(count, reserve, s.context_size);
    }
    // The last sampled token is never evaluated, so `limit` tokens need count + limit - 1 cells.
    const int limit = std::min(maximum, s.context_size - count);
    Json steering_info = nullptr;
    struct SteeringScope {
        llama_context *context;
        bool active = false;
        ~SteeringScope() {
            if (active) {
                llama_set_adapter_cvec(context, nullptr, 0, 0, -1, -1);
                llama_set_adapter_cvec_ablation(context, nullptr, 0, 0, 0.0f, -1, -1);
            }
        }
    } steering_scope{s.context.get()};
    if (request.contains("steering") && !request.at("steering").is_null()) {
        if (!s.info.value("steering_supported", false)) {
            throw std::invalid_argument("Steering is not supported for this model's architecture");
        }
        const auto &options = request.at("steering");
        const double strength = options.at("strength").get<double>();
        if (!std::isfinite(strength) || strength < steering_minimum || strength > steering_maximum || strength == 0) {
            throw std::invalid_argument("Steering strength must be nonzero and within [-1, 2]");
        }
        const auto vector = read_steering(options.at("path"), options.at("metadata"));
        const std::string model_hash = request.at("model_sha256").get<std::string>();
        if (vector.metadata.at("model_sha256") != model_hash ||
            (s.info.at("model_sha256").is_null() || s.info.at("model_sha256") != model_hash) ||
            vector.embedding != llama_model_n_embd(s.model.get()) ||
            vector.layer >= llama_model_n_layer(s.model.get()) ||
            (vector.blocks.size() > 1 && vector.blocks.back() != llama_model_n_layer(s.model.get()) - 1) ||
            vector.metadata.at("architecture") != s.info.at("architecture")) {
            throw std::invalid_argument("Steering vector is incompatible with the loaded model");
        }
        const int blocks = llama_model_n_layer(s.model.get());
        steering_info = vector.metadata;
        steering_info["strength"] = strength;
        steering_scope.active = true;
        if (strength > 0) {
            // Toward the positive side: add the unnormalized mean difference at its own block, where `strength`
            // 1 moves the residual stream by one mean negative-to-positive separation.
            const size_t entries = static_cast<size_t>(blocks - 1) * vector.embedding;
            if (entries > 4 * 1024 * 1024) throw std::invalid_argument("Steering workspace exceeds 16 MiB");
            std::vector<float> dense(entries, 0.0f);
            const float *direction = vector.row(vector.layer);
            for (int i = 0; i < vector.embedding; ++i) {
                const float value = static_cast<float>(direction[i] * strength);
                if (!std::isfinite(value)) throw std::invalid_argument("Scaled steering vector overflows");
                dense[static_cast<size_t>(vector.layer - 1) * vector.embedding + i] = value;
            }
            if (llama_set_adapter_cvec(s.context.get(), dense.data(), dense.size(), vector.embedding,
                                       vector.layer, vector.layer) != 0) {
                throw std::runtime_error("Cannot apply steering vector");
            }
            steering_info["mode"] = "addition";
            steering_info["blocks"] = Json::array({vector.layer});
            steering_info["workspace_bytes"] = dense.size() * sizeof(float);
        } else {
            // Away from the positive side: subtracting a fixed vector pushes residuals of every token, including
            // ones with no component along it, outside their range. Projecting a unit direction out of each block
            // output (its own direction when the vector has one per block) removes only the existing component;
            // -1 removes it entirely. Block 0 has no direction and is left unchanged (a zero row).
            std::vector<float> units(static_cast<size_t>(blocks) * vector.embedding, 0.0f);
            for (int block = 1; block < blocks; ++block) {
                const float *direction = vector.row(vector.blocks.size() == 1 ? vector.layer : block);
                if (direction == nullptr) throw std::invalid_argument("Steering vector lacks a decoder block");
                double squared = 0;
                for (int i = 0; i < vector.embedding; ++i) squared += static_cast<double>(direction[i]) * direction[i];
                const double norm = std::sqrt(squared);
                for (int i = 0; i < vector.embedding; ++i)
                    units[static_cast<size_t>(block) * vector.embedding + i] = static_cast<float>(direction[i] / norm);
            }
            if (llama_set_adapter_cvec_ablation(s.context.get(), units.data(), units.size(), vector.embedding,
                                                static_cast<float>(-strength), 1, blocks - 1) != 0) {
                throw std::runtime_error("Cannot apply steering ablation");
            }
            steering_info["mode"] = "ablation";
            steering_info["blocks"] = Json::array({1, blocks - 1});
            steering_info["workspace_bytes"] = units.size() * sizeof(float);
        }
    }
    // Every image is encoded before the prompt is evaluated and the projector is released at once: its weights
    // and encoder buffers are never resident together with the prompt's expert prefetch or during decoding.
    std::vector<std::vector<float>> image_embeddings;
    bool use_mrope = false;
    double encode_ms = 0;
    Json encode_memory = nullptr;
    if (has_media) {
        const auto encode_start = Clock::now();
        use_mrope = mtmd_decode_use_mrope(media.get());
        const size_t width = static_cast<size_t>(llama_model_n_embd_inp(s.model.get()));
        for (size_t c = 0; c < mtmd_input_chunks_size(chunks.get()); ++c) {
            const auto *chunk = mtmd_input_chunks_get(chunks.get(), c);
            if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                continue;
            }
            if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE ||
                mtmd_decode_use_non_causal(media.get(), chunk)) {
                throw std::runtime_error("This projector needs a decoding mode Equity does not support");
            }
            if (cancelled_) {
                break;
            }
            if (mtmd_encode_chunk(media.get(), chunk) != 0) {
                throw std::runtime_error("Image encoding failed; see native log");
            }
            const float *embedding = mtmd_get_output_embd(media.get());
            image_embeddings.emplace_back(embedding, embedding + mtmd_input_chunk_get_n_tokens(chunk) * width);
        }
        // Peak of the image path: projector weights and encoder buffers on top of everything else.
        encode_memory = process_memory();
        media.reset();
        encode_ms = milliseconds(encode_start);
    }
    // A chat turn's prompt starts with the previous turn's prompt and answer: when it extends exactly the tokens the
    // context still holds, only the new tokens are evaluated. Anything else rebuilds the entire prefix, which is
    // always safe for hybrid recurrent state and after cancellation. Reused and rebuilt states evaluate the same
    // tokens in different batch shapes: float rounding, which can flip near-tie expert choices (D027).
    const bool reusable = request.value("prompt_cache", true) && !has_media && !steering_scope.active && !s.draft &&
                          replay.empty();
    // A saved session stands in for the state this context no longer holds (another chat answered last, or the
    // model was loaded since). It is read only when its tokens are a strict prefix of this prompt; a session of this
    // chat that the prompt no longer extends (an edited or regenerated turn) or that this engine cannot read is
    // deleted, one of another model is kept for that model.
    if (session) {
        session_info = {{"status", "none"}, {"restored_tokens", 0}};
        const bool held = s.resident_valid && s.resident.size() < tokens.size() &&
                          std::equal(s.resident.begin(), s.resident.end(), tokens.begin());
        const std::string meta_path = session->path + ".json";
        std::error_code missing;
        if (!reusable || !session->restore) {
            session_info["status"] = "not_requested";
        } else if (held) {
            session_info["status"] = "in_memory";
        } else if (std::filesystem::exists(std::filesystem::path(session->path), missing) &&
                   std::filesystem::exists(std::filesystem::path(meta_path), missing)) {
            const auto restore_start = Clock::now();
            const char *status = nullptr;
            Json meta;
            std::vector<llama_token> saved;
            try {
                std::ifstream file{std::filesystem::path(meta_path)};
                meta = Json::parse(file);
                saved = session_tokens(session->path);
            } catch (const std::exception &) {
                status = "unreadable";
            }
            if (!status && (meta.value("format", std::string()) != session_format ||
                            meta.value("version", 0) != session_version ||
                            meta.value("engine", std::string()) != session_engine())) {
                status = "incompatible";
            }
            const Json &model_hash = s.info.at("model_sha256");
            const bool other_model = !status && (model_hash.is_null() || meta.value("model_sha256", Json()) != model_hash);
            if (!status && !other_model &&
                (saved.empty() || saved.size() >= tokens.size() || !std::equal(saved.begin(), saved.end(), tokens.begin()))) {
                status = "mismatch";
            }
            if (!status && !other_model) {
                llama_memory_clear(llama_get_memory(s.context.get()), true);
                std::vector<llama_token> loaded(saved.size());
                size_t loaded_count = 0;
                const size_t bytes = llama_state_seq_load_file(s.context.get(), session->path.c_str(), 0, loaded.data(),
                                                               loaded.size(), &loaded_count);
                if (!bytes || loaded_count != saved.size() || loaded != saved) {
                    llama_memory_clear(llama_get_memory(s.context.get()), true);
                    status = "failed";
                } else {
                    s.resident = std::move(saved);
                    s.resident_valid = true;
                    session_info = {{"status", "restored"}, {"restored_tokens", loaded_count}, {"bytes", bytes},
                                    {"restore_ms", milliseconds(restore_start)}};
                }
            }
            if (other_model) {
                session_info["status"] = "other_model";
            } else if (status) {
                remove_session(session->path);
                session_info["status"] = status;
            }
        }
    }
    size_t reused = 0;
    if (reusable && s.resident_valid && s.resident.size() < tokens.size() &&
        std::equal(s.resident.begin(), s.resident.end(), tokens.begin())) {
        reused = s.resident.size();
    } else {
        llama_memory_clear(llama_get_memory(s.context.get()), true);
    }
    s.resident_valid = false;
    // Every stage continues the same prefix; one that cannot (a node restarted, or missed a cancelled batch) makes
    // all of them rebuild it.
    const Json pipeline_sampling = {{"temperature", temperature}, {"seed", seed}};
    if (pipeline && !pipeline->begin(pipeline_sampling, static_cast<int>(reused))) {
        reused = 0;
        llama_memory_clear(llama_get_memory(s.context.get()), true);
        if (!pipeline->begin(pipeline_sampling, 0)) {
            throw std::runtime_error("A cluster node could not clear its state");
        }
    }
    // The expert cache stays warm across requests; per-request counters reset here and in-flight
    // speculative reads are drained on every exit path.
    struct RequestScope {
        ExpertStore *store;
        explicit RequestScope(ExpertStore *active) : store(active) {
            if (store) {
                store->begin_request();
            }
        }
        ~RequestScope() {
            if (store) {
                store->end_request();
            }
        }
    } request_scope(s.store.get());
    if (s.gpu) {
        s.gpu->begin_request();
    }
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
    if (temperature == 0) {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(20));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(0.95f, 1));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(static_cast<float>(temperature)));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(seed));
    }
    auto run = [&](llama_context *context, llama_batch_ext *batch) {
        if (cancelled_) {
            return false;
        }
        s.fit_threads();
        const int code = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch);
        if ((code != 0 || (s.store && s.store->aborted())) && !cancelled_) {
            const auto failure = s.store ? s.store->error() : std::string();
            throw std::runtime_error(failure.empty() ? "Decode failed with code " + std::to_string(code)
                                                     : "Expert streaming failed: " + failure);
        }
        return code == 0 && !cancelled_;
    };
    auto add = [](llama_batch_ext *batch, llama_token token, llama_pos pos, bool output) {
        const int idx = llama_batch_ext_add_token(batch, 0, token);
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
            (output && !llama_batch_ext_set_output_logits(batch, idx, true))) {
            throw std::runtime_error("Invalid native batch");
        }
        return idx;
    };
    // With a pipeline, this window's residual streams go through the other stages; the last one samples the last
    // row of the prompt's final batch and of every decoded token, exactly where llama_sampler_sample runs otherwise.
    Pipeline::Output remote;
    double pipeline_ms = 0;
    auto evaluate = [&](const llama_token *ids, int length, int position) {
        if (s.store) {
            s.store->hint_tokens(ids, length);
        }
        llama_batch_ext_clear(s.batch.get());
        for (int i = 0; i < length; ++i) {
            add(s.batch.get(), ids[i], position + i, !pipeline && i == length - 1);
        }
        if (!run(s.context.get(), s.batch.get())) {
            return false;
        }
        if (!pipeline) {
            return true;
        }
        const float *streams = llama_get_embeddings_nextn(s.context.get());
        if (!streams) {
            throw std::runtime_error("The layer window produced no residual streams");
        }
        const auto handed = Clock::now();
        remote = pipeline->forward(position, ids, length, streams, s.stage_width, position >= count,
                                   position + length >= count, hash_logits);
        pipeline_ms += milliseconds(handed);
        return !cancelled_;
    };
    // MTP pairing follows llama.cpp draft-mtp: the head sees token p with the target hidden state of
    // position p-1; pending_h carries the last hidden row across batches.
    double draft_ms = 0, mtp_ms = 0;
    auto mtp_process = [&](const llama_token *ids, int length, int position) {
        const auto begin = Clock::now();
        const float *h = llama_get_embeddings_nextn(s.context.get());
        if (!h) {
            throw std::runtime_error("Target produced no MTP hidden states");
        }
        s.verify_h.assign(h, h + length * s.n_embd);
        llama_batch_ext_clear(s.draft_batch.get());
        for (int i = 0; i < length; ++i) {
            const int idx = add(s.draft_batch.get(), ids[i], position + i, false);
            const float *row = i == 0 ? s.pending_h.data() : s.verify_h.data() + (i - 1) * s.n_embd;
            llama_batch_ext_set_embd_token(s.draft_batch.get(), idx, {row, 1, s.n_embd});
        }
        const bool ok = run(s.draft.get(), s.draft_batch.get());
        std::copy(s.verify_h.end() - s.n_embd, s.verify_h.end(), s.pending_h.begin());
        mtp_ms += milliseconds(begin);
        return ok;
    };
    // Accepted drafts of the last verification whose MTP rows are not in the draft memory yet. Their rows pair
    // input i with the target hidden state verify_h[i - 1], exactly as mtp_process would; the next draft run
    // carries them, so a decoding step runs the MTP head once.
    std::vector<llama_token> deferred;
    int deferred_position = 0;
    // Greedy autoregressive drafting on the MTP head. The row of `token` at `position` pairs it with pending_h,
    // the same input the old verify-side pass recomputed, so it stays in the draft memory; rows of the drafted
    // continuation are removed before verification. limit 0 only stores the rows.
    auto draft_tokens = [&](llama_token token, int position, int limit, std::vector<llama_token> &out) {
        const auto begin = Clock::now();
        out.clear();
        std::copy(s.pending_h.begin(), s.pending_h.end(), s.draft_h.begin());
        const int vocab_size = llama_vocab_n_tokens(vocab);
        bool ok = true;
        for (int i = 0; i < std::max(limit, 1); ++i) {
            llama_batch_ext_clear(s.draft_batch.get());
            if (i == 0) {
                for (size_t d = 0; d < deferred.size(); ++d) {
                    const int row = add(s.draft_batch.get(), deferred[d], deferred_position + static_cast<int>(d), false);
                    llama_batch_ext_set_embd_token(s.draft_batch.get(), row, {s.verify_h.data() + d * s.n_embd, 1, s.n_embd});
                }
            }
            const int idx = add(s.draft_batch.get(), token, position + i, limit > 0);
            llama_batch_ext_set_embd_token(s.draft_batch.get(), idx, {s.draft_h.data(), 1, s.n_embd});
            ok = run(s.draft.get(), s.draft_batch.get());
            if (!ok || limit == 0) {
                break;
            }
            const float *logits = llama_get_logits_ith(s.draft.get(), idx);
            const int best = static_cast<int>(std::max_element(logits, logits + vocab_size) - logits);
            if (s.draft_p_min > 0) {
                double sum = 0;
                for (int v = 0; v < vocab_size; ++v) {
                    sum += std::exp(static_cast<double>(logits[v] - logits[best]));
                }
                if (1.0 / sum < s.draft_p_min) {
                    break;
                }
            }
            out.push_back(best);
            const float *h = llama_get_embeddings_nextn_ith(s.draft.get(), idx);
            std::copy(h, h + s.n_embd, s.draft_h.begin());
            token = best;
        }
        deferred.clear();
        llama_memory_seq_rm(llama_get_memory(s.draft.get()), 0, position + 1, -1);
        draft_ms += milliseconds(begin);
        return ok;
    };
    // The MTP head pairs every prompt token with a target hidden state; image embeddings have no token to pair,
    // so prompts with images decode without drafting.
    const bool use_draft = s.draft && !has_media && !steering_scope.active;
    const bool speculative = use_draft && temperature == 0 && count >= 2;
    if (use_draft) {
        llama_memory_clear(llama_get_memory(s.draft.get()), true);
        std::fill(s.pending_h.begin(), s.pending_h.end(), 0.0f);
    }
    const bool replaying = !replay.empty();
    if (replaying && (count < 2 || steering_scope.active)) {
        throw std::invalid_argument("verify_replay needs a prompt of at least two tokens and no steering");
    }
    // With MTP the last prompt token is evaluated by the first verification batch, as in llama.cpp.
    const int prefill = speculative || replaying ? count - 1 : count;
    const auto prefill_start = Clock::now();
    bool ready = true;
    double image_ms = 0;
    if (!has_media) {
        for (int i = static_cast<int>(reused); i < prefill && ready; i += s.batch_size) {
            const int length = std::min(s.batch_size, prefill - i);
            ready = evaluate(tokens.data() + i, length, i) && (!use_draft || mtp_process(tokens.data() + i, length, i));
        }
    } else {
        const size_t width = static_cast<size_t>(llama_model_n_embd_inp(s.model.get()));
        ready = !cancelled_ && image_embeddings.size() == input.images.size();
        size_t image = 0;
        llama_pos position = 0;
        std::vector<mtmd_decoder_pos> relative;
        std::vector<llama_pos> rows;
        // GPU mode reads the whole prompt in shared batches of text tokens and image rows: every batch is one pass
        // over the streamed experts, and the short text chunks around an image cost a pass each otherwise.
        struct MixedEntry {
            llama_token token;
            const float *embedding;
            llama_pos positions[4];
        };
        std::vector<MixedEntry> mixed;
        const bool mix = s.gpu != nullptr;
        const auto mixed_start = Clock::now();
        for (size_t c = 0; c < mtmd_input_chunks_size(chunks.get()) && ready; ++c) {
            const auto *chunk = mtmd_input_chunks_get(chunks.get(), c);
            if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                size_t length = 0;
                const llama_token *ids = mtmd_input_chunk_get_tokens_text(chunk, &length);
                if (mix) {
                    for (size_t i = 0; i < length; ++i) {
                        mixed.push_back({ids[i], nullptr, {position + static_cast<llama_pos>(i), 0, 0, 0}});
                    }
                }
                for (size_t i = 0; i < length && ready && !mix; i += s.batch_size) {
                    const int part = static_cast<int>(std::min<size_t>(s.batch_size, length - i));
                    ready = evaluate(ids + i, part, position + static_cast<llama_pos>(i));
                }
                position += static_cast<llama_pos>(length);
                continue;
            }
            const auto image_start = Clock::now();
            const auto &embedding = image_embeddings[image++];
            const int length = static_cast<int>(mtmd_input_chunk_get_n_tokens(chunk));
            // M-RoPE: each embedding row has (t, y, x, z) positions from the image grid; otherwise positions are
            // consecutive. Same layout as mtmd-helper's decode_embd_batch.
            constexpr int sections = 4;
            rows.assign(static_cast<size_t>(length) * sections, 0);
            if (use_mrope) {
                relative.resize(length);
                mtmd_helper_image_get_decoder_pos(mtmd_input_chunk_get_tokens_image(chunk), position, relative.data());
                for (int r = 0; r < length; ++r) {
                    llama_pos *row = rows.data() + static_cast<size_t>(r) * sections;
                    row[0] = relative[r].t;
                    row[1] = relative[r].y;
                    row[2] = relative[r].x;
                    row[3] = relative[r].z;
                }
            } else {
                for (int r = 0; r < length; ++r) {
                    rows[static_cast<size_t>(r) * sections] = position + r;
                }
            }
            if (mix) {
                for (int r = 0; r < length; ++r) {
                    const llama_pos *row = rows.data() + static_cast<size_t>(r) * sections;
                    mixed.push_back({LLAMA_TOKEN_NULL, embedding.data() + r * width, {row[0], row[1], row[2], row[3]}});
                }
            }
            for (int first = 0; first < length && ready && !mix; first += s.batch_size) {
                llama_batch_ext_clear(s.batch.get());
                for (int r = first; r < std::min(length, first + s.batch_size); ++r) {
                    const int idx = llama_batch_ext_add_embd(s.batch.get(), 0, {embedding.data() + r * width, 1, width});
                    if (idx < 0 || !llama_batch_ext_set_pos(s.batch.get(), idx, rows.data() + static_cast<size_t>(r) * sections)) {
                        throw std::runtime_error("Invalid native image batch");
                    }
                }
                ready = run(s.context.get(), s.batch.get());
            }
            position += mtmd_input_chunk_get_n_pos(chunk);
            image_ms += milliseconds(image_start);
        }
        const int entries = static_cast<int>(mixed.size());
        for (int first = 0; first < entries && ready; first += s.batch_size) {
            llama_batch_ext_clear(s.batch.get());
            for (int e = first; e < std::min(entries, first + s.batch_size); ++e) {
                const MixedEntry &entry = mixed[e];
                if (entry.embedding) {
                    const int idx = llama_batch_ext_add_embd(s.batch.get(), 0, {entry.embedding, 1, width});
                    if (idx < 0 || !llama_batch_ext_set_pos(s.batch.get(), idx, entry.positions)) {
                        throw std::runtime_error("Invalid native image batch");
                    }
                } else {
                    add(s.batch.get(), entry.token, entry.positions[0], e == entries - 1);
                }
            }
            ready = run(s.context.get(), s.batch.get());
        }
        if (mix) {
            image_ms = milliseconds(mixed_start);
        }
        if (ready && position != positions) {
            throw std::runtime_error("Image prompt positions disagree with mtmd");
        }
        image_embeddings.clear();
        chunks.reset();
    }
    const double prefill_ms = milliseconds(prefill_start);
    const bool prefill_complete = ready;
    const bool capture_residency = request.value("diagnostic_residency", false);
    const Json weights_after_prefill = capture_residency && s.resident_weights
        ? s.resident_weights->statistics(true) : Json(nullptr);
    const Json experts_after_prefill = capture_residency && s.store ? s.store->residency() : Json(nullptr);
    if (s.gpu) {
        // Decoding stays on the CPU: the staging memory goes back to the expert cache's neighbours.
        s.gpu->release_staging();
    }
    if (s.store) {
        s.store->set_decode_phase(true);
    }
    std::unique_ptr<OpProfile> op_profile;
    if (request.value("profile_ops", false)) {
        if (s.gpu) {
            throw std::invalid_argument("profile_ops uses the CPU backend's node hook, which GPU mode owns");
        }
        if (!s.hooks.available()) {
            throw std::runtime_error("The CPU backend has no node hook for profile_ops");
        }
        op_profile = std::make_unique<OpProfile>();
        s.hooks.profile = op_profile.get();
        s.hooks.update();
    }
    // Detaches the profile also when decoding throws.
    struct ProfileDetach {
        NodeHooks &hooks;
        ~ProfileDetach() {
            hooks.profile = nullptr;
            hooks.update();
        }
    } profile_detach{s.hooks};
    // Decoding lends the expert cache the compute-buffer memory the prompt needed and decoding does not: released
    // now, measured after the first decode step (with a margin for what longer contexts add).
    std::unique_ptr<ComputePages> compute_pages;
    Json compute_lent = nullptr;
    if (s.reclaim_compute && ready) {
        compute_pages = std::make_unique<ComputePages>(s.context.get());
        compute_pages->release();
    }
    const auto lend_compute = [&] {
        constexpr uint64_t margin = 32ull << 20;
        const uint64_t used = compute_pages->resident();
        const uint64_t lent = compute_pages->bytes > used + margin ? compute_pages->bytes - used - margin : 0;
        s.store->set_decode_extra(lent);
        compute_lent = {{"compute_buffer_bytes", compute_pages->bytes}, {"decode_resident_bytes", used}, {"lent_bytes", lent}};
        compute_pages.reset();
    };
    const auto decode_cpu_start = process_cpu();
    const auto decode_start = Clock::now();
    auto last_token = decode_start;
    std::vector<double> latencies;
    std::vector<llama_token> generated;
    generated.reserve(std::min(limit, 1 << 16));
    latencies.reserve(std::min(limit, 1 << 16));
    const bool capture = request.value("capture_logits", false);
    Json first_logits = nullptr;
    Json logits_hashes = hash_logits ? Json::array() : Json(nullptr);
    size_t logits_rows = 0;
    Json ttft = nullptr;
    Json first_visible = nullptr;
    std::string text;
    std::string reason = ready ? "length" : "cancelled";
    // With thinking, the answer follows the closing tag; tokens up to and including it are reasoning.
    static constexpr std::string_view think_end = "</think>";
    size_t reasoning_tokens = 0;
    Json reasoning_ms = nullptr;
    Json first_answer = nullptr;
    // Records one sampled token; false when EOS or the output limit ends generation.
    auto push = [&](llama_token token) {
        if (!ignore_eos && llama_vocab_is_eog(vocab, token)) {
            reason = "eos";
            return false;
        }
        if (generated.empty()) {
            ttft = milliseconds(start);
        }
        const auto chunk = piece(vocab, token);
        if (first_visible.is_null() && chunk.find_first_not_of(" \n\r\t") != std::string::npos) {
            first_visible = milliseconds(start);
        }
        latencies.push_back(milliseconds(last_token));
        last_token = Clock::now();
        text += chunk;
        generated.push_back(token);
        if (thinking) {
            if (reasoning_ms.is_null()) {
                // The tag may arrive split across pieces: search only where the newest piece could complete it.
                const size_t from = text.size() - std::min(text.size(), chunk.size() + think_end.size());
                if (text.find(think_end, from) != std::string::npos) {
                    reasoning_ms = milliseconds(decode_start);
                    reasoning_tokens = generated.size();
                }
            } else if (first_answer.is_null() && chunk.find_first_not_of(" \n\r\t") != std::string::npos) {
                first_answer = milliseconds(start);
            }
        }
        if (emit) {
            emit(chunk);
        }
        return static_cast<int>(generated.size()) < limit;
    };
    int steps = 0, drafted = 0, accepted_total = 0;
    int replay_agreements = 0, replay_compared = 0;
    double lookup_ms = 0;
    if (replaying) {
        llama_token last = tokens[count - 1];
        int past = count - 1;
        size_t next = 0; // the reference token the next step's first row predicts
        std::array<int, 7> trials{};
        // Row i's greedy token against the reference: how far the replay's text is from the target's own (a check of
        // the setup, not of exactness: batch shapes can round floats differently).
        const auto agrees = [&](int row, llama_token expected) {
            ++replay_compared;
            replay_agreements += llama_sampler_sample(sampler.get(), s.context.get(), row) == expected;
        };
        while (ready && next < replay.size()) {
            if (cancelled_) {
                reason = "cancelled";
                break;
            }
            const int proposals = std::min({replay_draft_max, static_cast<int>(replay.size() - next - 1),
                                            limit - static_cast<int>(generated.size()) - 1});
            int accepted = 0;
            // Each reached depth has its own evenly spread conditional acceptance schedule. A single global
            // schedule would cap consecutive successes and could never exercise a long accepted prefix at 0.65.
            for (; accepted < proposals; ++accepted) {
                const int trial = ++trials[accepted];
                if (std::floor(trial * replay_acceptance) == std::floor((trial - 1) * replay_acceptance)) {
                    break;
                }
            }
            llama_batch_ext_clear(s.batch.get());
            add(s.batch.get(), last, past, true);
            for (int i = 0; i < proposals; ++i) {
                llama_token draft = replay[next + i];
                if (i == accepted) {
                    const llama_token later = replay[next + i + 1];
                    draft = later != draft ? later : (draft + 1) % llama_vocab_n_tokens(vocab);
                }
                add(s.batch.get(), draft, past + i + 1, true);
            }
            if (!run(s.context.get(), s.batch.get())) {
                reason = "cancelled";
                break;
            }
            ++steps;
            drafted += proposals;
            bool more = true;
            int advanced = 0;
            for (int i = 0; i <= accepted && more; ++i) {
                agrees(i, replay[next + i]);
                more = push(replay[next + i]);
                ++advanced;
                accepted_total += i < accepted;
            }
            // Keep the accepted inputs; the emitted bonus token has not been evaluated. Discard all later rows.
            next += advanced;
            past += advanced;
            last = replay[next - 1];
            if (!llama_memory_seq_rm(llama_get_memory(s.context.get()), 0, past, -1)) {
                throw std::runtime_error("The context cannot roll back a rejected draft; load with rollback_slots");
            }
            if (!more) {
                break;
            }
        }
        if (ready && reason != "cancelled" && static_cast<int>(generated.size()) < limit && next >= replay.size()) {
            reason = "replay_end";
        }
    } else if (lookup_max > 0) {
        std::vector<llama_token> history = tokens;
        history.reserve(tokens.size() + limit);
        std::vector<llama_token> drafts;
        drafts.reserve(lookup_max);
        llama_token last = 0;
        int past = count;
        bool more = false;
        // Use the normal full-prompt prefill and first sample. Besides identical first logits, this preserves
        // prompt/session reuse: after verification the state contains every emitted token except the last one.
        if (ready && !cancelled_) {
            if (capture) {
                const float *logits = llama_get_logits_ith(s.context.get(), -1);
                first_logits = std::vector<float>(logits, logits + llama_vocab_n_tokens(vocab));
            }
            last = llama_sampler_sample(sampler.get(), s.context.get(), -1);
            more = push(last);
            if (!generated.empty()) {
                history.push_back(last);
            }
        } else if (cancelled_) {
            reason = "cancelled";
        }
        while (ready && more) {
            if (cancelled_) {
                reason = "cancelled";
                break;
            }
            const int room = limit - static_cast<int>(generated.size());
            const auto lookup_start = Clock::now();
            lookup_drafts(history, std::min(lookup_max, room - 1), drafts);
            lookup_ms += milliseconds(lookup_start);
            llama_batch_ext_clear(s.batch.get());
            add(s.batch.get(), last, past, true);
            for (size_t i = 0; i < drafts.size(); ++i) {
                add(s.batch.get(), drafts[i], past + static_cast<int>(i) + 1, true);
            }
            if (!run(s.context.get(), s.batch.get())) {
                reason = "cancelled";
                break;
            }
            int accepted = 0;
            more = true;
            for (size_t i = 0; i <= drafts.size(); ++i) {
                const auto token = llama_sampler_sample(sampler.get(), s.context.get(), static_cast<int>(i));
                const size_t before = generated.size();
                more = push(token);
                if (generated.size() != before) {
                    history.push_back(token);
                }
                last = token;
                if (!more || i == drafts.size() || token != drafts[i]) {
                    break;
                }
                ++accepted;
            }
            ++steps;
            drafted += static_cast<int>(drafts.size());
            accepted_total += accepted;
            past += accepted + 1;
            if (!llama_memory_seq_rm(llama_get_memory(s.context.get()), 0, past, -1)) {
                throw std::runtime_error("Target memory cannot roll back rejected lookup tokens");
            }
            if (!more) {
                break;
            }
        }
    } else if (!speculative) {
        if (ready && capture) {
            const float *logits = llama_get_logits_ith(s.context.get(), -1);
            first_logits = std::vector<float>(logits, logits + llama_vocab_n_tokens(vocab));
        }
        std::ofstream logits_file;
        if (!logits_path.empty()) {
            logits_file.open(std::filesystem::path(logits_path), std::ios::binary | std::ios::trunc);
            if (!logits_file) {
                throw std::runtime_error("Cannot open diagnostic_logits_path");
            }
        }
        for (int i = 0; ready; ++i) {
            if (cancelled_) {
                reason = "cancelled";
                break;
            }
            const size_t vocab_bytes = static_cast<size_t>(llama_vocab_n_tokens(vocab)) * sizeof(float);
            if (pipeline && (remote.token < 0 || remote.token >= llama_vocab_n_tokens(vocab))) {
                throw std::runtime_error("The cluster's last stage returned no valid token");
            }
            if (hash_logits) {
                logits_hashes.push_back(pipeline ? remote.logits_sha256
                                                 : hash_sha256_hex(llama_get_logits_ith(s.context.get(), -1), vocab_bytes));
            }
            if (logits_file.is_open()) {
                logits_file.write(reinterpret_cast<const char *>(llama_get_logits_ith(s.context.get(), -1)),
                                  static_cast<std::streamsize>(vocab_bytes));
                ++logits_rows;
            }
            const auto token = pipeline ? remote.token
                               : forced.empty() ? llama_sampler_sample(sampler.get(), s.context.get(), -1) : forced[i];
            if (!push(token)) {
                break;
            }
            if (!forced.empty() && i + 1 == static_cast<int>(forced.size())) {
                reason = "forced_end"; // the last forced token is not evaluated: nothing follows it
                break;
            }
            if (!evaluate(&token, 1, positions + i)) {
                reason = "cancelled";
                break;
            }
            if (compute_pages) {
                lend_compute();
            }
        }
        if (logits_file.is_open()) {
            logits_file.close();
            if (!logits_file) {
                throw std::runtime_error("Writing diagnostic_logits_path failed");
            }
        }
    } else {
        llama_token last = tokens[count - 1];
        int past = count - 1;
        std::vector<llama_token> draft, inputs;
        while (ready) {
            if (cancelled_) {
                reason = "cancelled";
                break;
            }
            const int room = limit - static_cast<int>(generated.size());
            draft.clear();
            if (!draft_tokens(last, past, room > 1 ? std::min(s.draft_max, room - 1) : 0, draft)) {
                reason = "cancelled";
                break;
            }
            inputs.assign(1, last);
            inputs.insert(inputs.end(), draft.begin(), draft.end());
            llama_batch_ext_clear(s.batch.get());
            for (size_t i = 0; i < inputs.size(); ++i) {
                add(s.batch.get(), inputs[i], past + static_cast<int>(i), true);
            }
            if (s.store) {
                s.store->hint_tokens(inputs.data(), static_cast<int>(inputs.size()));
            }
            if (!run(s.context.get(), s.batch.get())) {
                reason = "cancelled";
                break;
            }
            const float *verify_h = llama_get_embeddings_nextn(s.context.get());
            if (!verify_h) {
                throw std::runtime_error("Target produced no MTP hidden states");
            }
            s.verify_h.assign(verify_h, verify_h + inputs.size() * s.n_embd);
            if (capture && first_logits.is_null()) {
                const float *logits = llama_get_logits_ith(s.context.get(), 0);
                first_logits = std::vector<float>(logits, logits + llama_vocab_n_tokens(vocab));
            }
            // Row i holds the target prediction after input i; drafts are kept while they match it.
            int accepted = 0;
            bool more = true;
            for (size_t i = 0; i < inputs.size(); ++i) {
                const auto token = llama_sampler_sample(sampler.get(), s.context.get(), static_cast<int>(i));
                more = push(token);
                last = token;
                if (!more || i == draft.size() || token != draft[i]) {
                    break;
                }
                ++accepted;
            }
            ++steps;
            drafted += static_cast<int>(draft.size());
            accepted_total += accepted;
            std::copy(s.verify_h.begin() + accepted * s.n_embd, s.verify_h.begin() + (accepted + 1) * s.n_embd,
                      s.pending_h.begin());
            deferred.assign(inputs.begin() + 1, inputs.begin() + 1 + accepted);
            deferred_position = past + 1;
            past += accepted + 1;
            if (!llama_memory_seq_rm(llama_get_memory(s.context.get()), 0, past, -1)) {
                throw std::runtime_error("Target memory cannot roll back rejected draft tokens");
            }
            llama_memory_seq_rm(llama_get_memory(s.draft.get()), 0, past, -1);
            if (!more) {
                break;
            }
        }
    }
    if (s.store) {
        s.store->set_decode_phase(false);
    }
    // The other devices' own counters for this request, while their stage state is still this request's.
    const Json node_statistics = pipeline && !cancelled_ ? pipeline->finish() : Json(nullptr);
    if (reason == "length" && limit < maximum && static_cast<int>(generated.size()) >= limit) {
        reason = "context"; // the window filled before max_tokens
    }
    s.hooks.profile = nullptr;
    s.hooks.update();
    const Json op_rows = op_profile ? op_profile->finish(generated.size()) : Json(nullptr);
    op_profile.reset();
    const double decode_ms = milliseconds(decode_start);
    const bool reasoning_complete = !reasoning_ms.is_null();
    if (thinking && !reasoning_complete) {
        reasoning_tokens = generated.size();
    }
    const Json decode_cpu = counter_delta(decode_cpu_start, process_cpu());
    const double total_ms = milliseconds(start);
    Json expert_stats = nullptr;
    const auto drain_start = Clock::now();
    double drain_ms = 0;
    if (s.store) {
        s.store->end_request();
        drain_ms = milliseconds(drain_start);
        expert_stats = s.store->statistics();
    }
    Json result = {
        {"schema_version", 1},
        {"configuration", s.info},
        {"steering", steering_info},
        {"sampling",
         {{"temperature", temperature},
          {"top_k", temperature > 0 ? 20 : 0},
          {"top_p", temperature > 0 ? 0.95 : 1.0},
          {"seed", seed},
          {"thinking", thinking},
          {"ignore_eos", ignore_eos}}},
        {"prompt_tokens", count},
        // Prompt tokens whose state the previous turn left in the context; only the others were evaluated.
        {"reused_prompt_tokens", reused},
        {"threads_at_end", s.pool_threads},
        {"thread_pool_rebuilds", s.pool_changes - pool_changes_before},
        {"prompt_images", input.images.size()},
        {"image_projector_load_ms", has_media ? Json(media_load_ms) : Json(nullptr)},
        {"image_encode_ms", has_media ? Json(encode_ms) : Json(nullptr)},
        {"image_prefill_ms", has_media ? Json(image_ms) : Json(nullptr)},
        {"memory_after_image_encode", encode_memory},
        {"expert_cache_released_bytes", cache_released},
        {"generated_tokens", generated.size()},
        {"prefill_ms", prefill_ms},
        {"prefill_tokens_per_second",
         prefill_complete && count > static_cast<int>(reused) ? Json((count - static_cast<int>(reused)) * 1000 / prefill_ms)
                                                               : Json(nullptr)},
        {"ttft_ms", ttft},
        {"first_visible_piece_ms", first_visible},
        {"first_answer_content_ms", thinking ? first_answer : first_visible},
        {"decode_ms", decode_ms},
        {"total_ms", total_ms},
        {"decode_tokens_per_second", generated.size() * 1000.0 / decode_ms},
        {"token_latency_ms", latencies},
        {"token_latency_p50_ms", latencies.empty() ? Json(nullptr) : Json(percentile(latencies, 0.50))},
        {"token_latency_p95_ms", latencies.empty() ? Json(nullptr) : Json(percentile(latencies, 0.95))},
        {"token_latency_p99_ms", latencies.empty() ? Json(nullptr) : Json(percentile(latencies, 0.99))},
        {"termination", reason},
        {"memory_before", memory_before},
        {"memory_after", process_memory()},
        {"resident_weights_after_prefill", weights_after_prefill},
        {"expert_residency_after_prefill", experts_after_prefill},
        {"resident_weights_after_decode", capture_residency && s.resident_weights
            ? s.resident_weights->statistics(true) : Json(nullptr)},
        {"expert_residency_after_decode", capture_residency && s.store ? s.store->residency() : Json(nullptr)},
        {"decode_process_cpu", decode_cpu},
        {"reasoning_tokens", thinking ? Json(reasoning_tokens) : Json(nullptr)},
        {"answer_tokens", thinking ? Json(generated.size() - reasoning_tokens) : Json(nullptr)},
        // Decoding time until the closing tag; the whole decode when the limit or a stop came first.
        {"reasoning_ms", thinking ? (reasoning_complete ? reasoning_ms : Json(decode_ms)) : Json(nullptr)},
        {"reasoning_complete", thinking ? Json(reasoning_complete) : Json(nullptr)},
        {"expert_cache_hits", expert_stats.is_null() ? Json(nullptr) : expert_stats["hits"]},
        {"expert_cache_misses", expert_stats.is_null() ? Json(nullptr) : expert_stats["misses"]},
        {"expert_io_wait_ms", expert_stats.is_null() ? Json(nullptr) : expert_stats["io_wait_ms"]},
        {"expert_cache", expert_stats},
        {"expert_io_drain_ms", s.store ? Json(drain_ms) : Json(nullptr)},
        {"op_profile", op_rows},
        {"decode_compute_lent", compute_lent},
        {"gpu_offload", s.gpu ? s.gpu->statistics() : Json(nullptr)},
        {"speculative", speculative ? Json{{"verification_steps", steps},
                                           {"drafted_tokens", drafted},
                                           {"accepted_tokens", accepted_total},
                                           {"acceptance_rate", drafted ? Json(double(accepted_total) / drafted) : Json(nullptr)},
                                           {"tokens_per_step", steps ? Json(double(generated.size()) / steps) : Json(nullptr)},
                                           {"draft_ms", draft_ms},
                                           {"mtp_process_ms", mtp_ms}}
                                    : Json(nullptr)},
        // No draft head ran: its cost is not in decode_ms.
        {"verify_replay", replaying ? Json{{"verification_steps", steps},
                                          {"draft_max", replay_draft_max},
                                          {"drafted_tokens", drafted},
                                          {"acceptance_requested", replay_acceptance},
                                          {"accepted_drafts", accepted_total},
                                          {"acceptance_rate", drafted ? Json(double(accepted_total) / drafted) : Json(nullptr)},
                                          {"tokens_per_step", steps ? Json(double(generated.size()) / steps) : Json(nullptr)},
                                          {"step_ms", steps ? Json(decode_ms / steps) : Json(nullptr)},
                                          {"target_agreement", replay_compared ? Json(double(replay_agreements) / replay_compared)
                                                                               : Json(nullptr)},
                                          {"draft_head_ms", nullptr}}
                                   : Json(nullptr)},
        {"prompt_lookup", lookup_max > 0 ? Json{{"draft_max", lookup_max},
                                                {"verification_steps", steps},
                                                {"drafted_tokens", drafted},
                                                {"accepted_tokens", accepted_total},
                                                {"acceptance_rate", drafted ? Json(double(accepted_total) / drafted) : Json(nullptr)},
                                                {"tokens_per_step", steps ? Json(double(generated.size()) / steps) : Json(nullptr)},
                                                {"lookup_ms", lookup_ms}}
                                          : Json(nullptr)},
        {"energy_joules", nullptr},
        {"text", text},
        {"token_ids", generated},
        {"first_logits", first_logits},
        {"diagnostic_logits_sha256", logits_hashes},
        {"forced_tokens", forced.empty() ? Json(nullptr) : Json(forced.size())},
        {"diagnostic_logits_rows", logits_path.empty() ? Json(nullptr) : Json(logits_rows)},
        {"vocabulary_size", llama_vocab_n_tokens(vocab)},
        // Wall time from handing a batch's streams on until the last stage answered, prompt and answer together.
        {"cluster", pipeline ? Json{{"remote_ms", pipeline_ms}, {"stages", pipeline->statistics()}, {"nodes", node_statistics}}
                             : Json(nullptr)}};
    // The context keeps this turn's state when it holds exactly the prompt and the evaluated answer: an answer that
    // ended at the output limit has its last token sampled but not evaluated; EOS is never part of the answer.
    if (reusable && prefill_complete && reason != "cancelled" && !cancelled_) {
        const size_t evaluated = generated.size() -
            ((reason == "length" || reason == "context" || reason == "forced_end") && !generated.empty() ? 1 : 0);
        s.resident = std::move(tokens);
        s.resident.insert(s.resident.end(), generated.begin(), generated.begin() + static_cast<ptrdiff_t>(evaluated));
        s.resident_valid = true;
    } else {
        llama_memory_clear(llama_get_memory(s.context.get()), true);
    }
    // A state is written only when the chat's next prompt will extend it: rendered with this answer and a following
    // user message, the template must reproduce the context's tokens. Templates that render earlier answers
    // differently (D027) and answers that re-tokenize differently would otherwise write a session per turn only to
    // delete it on the next.
    bool extendable = false;
    if (session && session->save && s.resident_valid && !s.info.at("model_sha256").is_null()) {
        try {
            Json next = input.messages;
            next.push_back({{"role", "assistant"}, {"content", text}});
            next.push_back({{"role", "user"}, {"content", "."}});
            const auto rendered = render_chat(s.chat_template, next, thinking, piece(vocab, llama_vocab_bos(vocab)),
                                              piece(vocab, llama_vocab_eos(vocab)));
            const int size = -llama_tokenize(vocab, rendered.data(), static_cast<int>(rendered.size()), nullptr, 0, true, true);
            std::vector<llama_token> rendered_tokens(std::max(size, 0));
            extendable = size > 0 && static_cast<size_t>(size) > s.resident.size() &&
                         llama_tokenize(vocab, rendered.data(), static_cast<int>(rendered.size()), rendered_tokens.data(),
                                        size, true, true) == size &&
                         std::equal(s.resident.begin(), s.resident.end(), rendered_tokens.begin());
        } catch (const std::exception &) {
            extendable = false;
        }
        if (!extendable) {
            session_info["save_skipped"] = "not_extendable";
        }
    }
    // The completed turn's state replaces the chat's session: written beside it and renamed, so a failure or a crash
    // leaves the previous session (an earlier prefix of the same chat) or none. A turn whose state is not reusable
    // (cancelled, steered, images) leaves the previous session in place.
    if (session && session->save && s.resident_valid && !s.info.at("model_sha256").is_null() &&
        (extendable || session->force)) {
        const auto save_start = Clock::now();
        const std::string partial = session->path + ".partial", meta_partial = session->path + ".json.partial";
        try {
            // A bare file name has no parent; libc++ fails create_directories("").
            if (const auto parent = std::filesystem::path(session->path).parent_path(); !parent.empty()) {
                std::filesystem::create_directories(parent);
            }
            const size_t bytes = llama_state_seq_save_file(s.context.get(), partial.c_str(), 0, s.resident.data(),
                                                           s.resident.size());
            if (!bytes) {
                throw std::runtime_error("the context state could not be written");
            }
            {
                std::ofstream meta(std::filesystem::path(meta_partial), std::ios::trunc);
                meta << Json({{"format", session_format},
                              {"version", session_version},
                              {"engine", session_engine()},
                              {"model_sha256", s.info.at("model_sha256")},
                              {"architecture", s.info.at("architecture")},
                              {"tokens", s.resident.size()},
                              {"bytes", bytes}})
                            .dump();
                if (!meta.flush()) {
                    throw std::runtime_error("the session record could not be written");
                }
            }
            std::filesystem::rename(std::filesystem::path(partial), std::filesystem::path(session->path));
            std::filesystem::rename(std::filesystem::path(meta_partial), std::filesystem::path(session->path + ".json"));
            session_info["saved_tokens"] = s.resident.size();
            session_info["saved_bytes"] = bytes;
            session_info["save_ms"] = milliseconds(save_start);
        } catch (const std::exception &error) {
            std::error_code ignored;
            std::filesystem::remove(std::filesystem::path(partial), ignored);
            std::filesystem::remove(std::filesystem::path(meta_partial), ignored);
            session_info["save_error"] = error.what();
        }
    }
    if (session) {
        result["session"] = session_info;
    }
    return result;
}

size_t Engine::stage_width() const {
    return state_ ? state_->stage_width : 0;
}

Json Engine::stage_statistics() const {
    if (!state_) {
        return nullptr;
    }
    return {{"expert_cache", state_->store ? state_->store->statistics() : Json(nullptr)}, {"memory", process_memory()},
            {"positions", state_->stage_past}};
}

bool Engine::stage_begin(const Json &sampling, int reused) {
    if (!state_) {
        throw std::runtime_error("Load a model first");
    }
    auto &s = *state_;
    if (!s.windowed) {
        throw std::invalid_argument("Cluster stages need a load with layer_window");
    }
    if (reused < 0 || reused >= s.context_size) {
        throw std::invalid_argument("reused positions outside the loaded context");
    }
    if (reused > 0 && reused != s.stage_past) {
        return false;
    }
    if (s.stage_open && s.store) {
        s.store->set_decode_phase(false);
        s.store->end_request();
    }
    s.stage_open = false;
    if (reused == 0) {
        llama_memory_clear(llama_get_memory(s.context.get()), true);
        s.stage_past = 0;
    }
    if (s.window_head) {
        // The same chain generate() builds, so the coordinator's request samples as it would on one device.
        const int seed = integer(sampling, "seed", 42, 0, 2147483647);
        const double temperature = sampling.value("temperature", 0.0);
        if (!std::isfinite(temperature) || temperature < 0 || temperature > 2) {
            throw std::invalid_argument("temperature must be in [0, 2]");
        }
        s.stage_sampler.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        if (temperature == 0) {
            llama_sampler_chain_add(s.stage_sampler.get(), llama_sampler_init_greedy());
        } else {
            llama_sampler_chain_add(s.stage_sampler.get(), llama_sampler_init_top_k(20));
            llama_sampler_chain_add(s.stage_sampler.get(), llama_sampler_init_top_p(0.95f, 1));
            llama_sampler_chain_add(s.stage_sampler.get(), llama_sampler_init_temp(static_cast<float>(temperature)));
            llama_sampler_chain_add(s.stage_sampler.get(), llama_sampler_init_dist(seed));
        }
    }
    if (s.store) {
        s.store->begin_request();
    }
    s.stage_open = true;
    s.stage_decode = false;
    return true;
}

Engine::StageResult Engine::stage_forward(const StageStep &step) {
    if (!state_) {
        throw std::runtime_error("Load a model first");
    }
    auto &s = *state_;
    if (!s.stage_open) {
        throw std::runtime_error("No cluster request is open on this node");
    }
    if (step.count <= 0 || step.count > s.batch_size || !step.tokens) {
        throw std::invalid_argument("A stage batch must hold 1..batch tokens");
    }
    if (step.position != s.stage_past || step.position + step.count > s.context_size) {
        throw std::runtime_error("The node's state does not continue at this batch's position");
    }
    if ((s.window_begin > 0) != (step.streams != nullptr)) {
        throw std::invalid_argument(s.window_begin > 0 ? "This layer window needs the residual streams"
                                                       : "The window at layer 0 starts from tokens, not streams");
    }
    if ((step.sample || step.hash_logits) && !s.window_head) {
        throw std::invalid_argument("Only the window with the output head samples");
    }
    const auto *vocab = llama_model_get_vocab(s.model.get());
    const int vocab_size = llama_vocab_n_tokens(vocab);
    llama_batch_ext_clear(s.batch.get());
    for (int i = 0; i < step.count; ++i) {
        if (step.tokens[i] < 0 || step.tokens[i] >= vocab_size) {
            throw std::invalid_argument("Stage token outside the vocabulary");
        }
        const int idx = llama_batch_ext_add_token(s.batch.get(), 0, step.tokens[i]);
        const llama_pos pos = step.position + i;
        // Every batch's last row is an output where the window holds the head, as generate() marks it.
        const bool output = s.window_head && i == step.count - 1;
        if (idx < 0 || !llama_batch_ext_set_pos(s.batch.get(), idx, &pos) ||
            (output && !llama_batch_ext_set_output_logits(s.batch.get(), idx, true)) ||
            (step.streams && !llama_batch_ext_set_embd_token(s.batch.get(), idx,
                                                             {step.streams + static_cast<size_t>(i) * s.stage_width, 1, s.stage_width}))) {
            throw std::runtime_error("Invalid stage batch");
        }
    }
    if (step.decode && !s.stage_decode && s.store) {
        s.store->set_decode_phase(true);
        s.stage_decode = true;
    }
    // Until this batch completes the node's state is unknown to the coordinator: a failure or a cancellation leaves
    // it to be rebuilt.
    const int past = s.stage_past;
    s.stage_past = -1;
    s.fit_threads();
    const auto begin = Clock::now();
    const int code = llama_process(s.context.get(), LLAMA_PROCESS_TYPE_DECODE, s.batch.get());
    StageResult result;
    result.compute_ms = milliseconds(begin);
    if (cancelled_) {
        throw std::runtime_error("Stage cancelled");
    }
    if (code != 0 || (s.store && s.store->aborted())) {
        const auto failure = s.store ? s.store->error() : std::string();
        throw std::runtime_error(failure.empty() ? "Stage decode failed with code " + std::to_string(code)
                                                 : "Expert streaming failed: " + failure);
    }
    s.stage_past = past + step.count;
    if (!s.window_head) {
        result.streams = llama_get_embeddings_nextn(s.context.get());
        if (!result.streams) {
            throw std::runtime_error("The layer window produced no residual streams");
        }
        return result;
    }
    if (step.hash_logits) {
        result.logits_sha256 = hash_sha256_hex(llama_get_logits_ith(s.context.get(), -1), static_cast<size_t>(vocab_size) * sizeof(float));
    }
    if (step.sample) {
        result.token = llama_sampler_sample(s.stage_sampler.get(), s.context.get(), -1);
    }
    return result;
}
} // namespace eqt
