#include "expert_server.h"

#include "expert_pack.h"
#include "expert_store.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <regex>
#include <stdexcept>
#include <unordered_map>

namespace eqt {
namespace {
using Clock = std::chrono::steady_clock;

double since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int64_t integer_key(const gguf_context *meta, const std::string &key) {
    const int64_t id = gguf_find_key(meta, key.c_str());
    if (id < 0) {
        return -1;
    }
    switch (gguf_get_kv_type(meta, id)) {
    case GGUF_TYPE_UINT32: return gguf_get_val_u32(meta, id);
    case GGUF_TYPE_INT32: return gguf_get_val_i32(meta, id);
    case GGUF_TYPE_UINT64: return static_cast<int64_t>(gguf_get_val_u64(meta, id));
    case GGUF_TYPE_INT64: return gguf_get_val_i64(meta, id);
    case GGUF_TYPE_UINT16: return gguf_get_val_u16(meta, id);
    default: return -1;
    }
}

int option(const Json &options, const char *key, int fallback, int low, int high) {
    const int value = options.value(key, fallback);
    if (value < low || value > high) {
        throw std::invalid_argument(std::string(key) + " is out of range");
    }
    return value;
}
} // namespace

ExpertServer::ExpertServer(const std::string &path, const Json &options) : meta_(nullptr, gguf_free) {
    const auto start = Clock::now();
    init_backends();
    meta_.reset(gguf_init_from_file(path.c_str(), {/*no_alloc =*/true, /*ctx =*/&shapes_}));
    if (!meta_ || !shapes_) {
        throw std::runtime_error("Cannot parse GGUF metadata");
    }
    const int64_t arch_key = gguf_find_key(meta_.get(), "general.architecture");
    const std::string arch = arch_key >= 0 ? gguf_get_val_str(meta_.get(), arch_key) : "";
    if (arch != "qwen4exp") {
        throw std::runtime_error("Expert parallelism is implemented for qwen4exp models");
    }
    const int64_t experts_used = integer_key(meta_.get(), arch + ".expert_used_count");
    if (experts_used < 1) {
        throw std::runtime_error("The model names no expert_used_count");
    }
    threads_ = option(options, "threads", 4, 1, 64);
    ExpertOptions expert_options;
    expert_options.budget_bytes = static_cast<uint64_t>(option(options, "expert_cache_mib", 1024, 64, 1 << 20)) << 20;
    expert_options.io_threads = option(options, "io_threads", 8, 1, 16);
    expert_options.demand_threads = option(options, "demand_io_threads", std::min(4, expert_options.io_threads - 1), 0, 15);
    expert_options.direct_io = options.value("direct_io", false);
    expert_options.coalesce_kib = option(options, "coalesce_kib", 0, 0, 65536);
    expert_options.coalesce_gap = option(options, "coalesce_gap", 1, 0, 8);
    expert_options.pack_path = options.value("expert_pack", std::string());
    expert_options.pack_split = option(options, "expert_pack_split", 1, 1, 4);
    expert_options.slots = true;
    expert_options.cpu_hooks = false;
    store_ = std::make_unique<ExpertStore>(path, expert_options, cancelled_);

    // The routed banks, as the model loader would create them, placed by the store's buffer type.
    const std::regex routed(routed_bank_pattern);
    std::unordered_map<std::string, uint64_t> offsets;
    std::vector<std::string> names;
    for (int64_t i = 0; i < gguf_get_n_tensors(meta_.get()); ++i) {
        const char *name = gguf_get_tensor_name(meta_.get(), i);
        if (std::regex_search(name, routed)) {
            offsets[name] = gguf_get_data_offset(meta_.get()) + gguf_get_tensor_offset(meta_.get(), i);
            names.emplace_back(name);
        }
    }
    if (names.empty()) {
        throw std::runtime_error("The model has no routed expert banks");
    }
    store_->set_source_offsets(offsets);
    banks_ = ggml_init({ggml_tensor_overhead() * names.size(), nullptr, /*no_alloc =*/true});
    std::vector<ggml_tensor *> tensors;
    for (const auto &name : names) {
        ggml_tensor *bank = ggml_dup_tensor(banks_, ggml_get_tensor(shapes_, name.c_str()));
        ggml_set_name(bank, name.c_str());
        int layer = -1;
        char role[32] = {};
        if (std::sscanf(name.c_str(), "blk.%d.ffn_%31[a-z_].weight", &layer, role) != 2 || layer < 0) {
            throw std::runtime_error("Unexpected routed bank name: " + name);
        }
        if (static_cast<int>(layers_.size()) <= layer) {
            layers_.resize(static_cast<size_t>(layer) + 1);
        }
        auto &banks = layers_[static_cast<size_t>(layer)];
        if (std::strcmp(role, "gate_exps") == 0) {
            banks.gate = bank;
        } else if (std::strcmp(role, "up_exps") == 0) {
            banks.up = bank;
        } else if (std::strcmp(role, "down_exps") == 0) {
            banks.down = bank;
            width_ = static_cast<size_t>(bank->ne[1]);
        } else {
            throw std::runtime_error("Fused gate and up banks are not served yet: " + name);
        }
        tensors.push_back(bank);
    }
    bank_buffer_ = ggml_backend_alloc_ctx_tensors_from_buft(banks_, store_->buffer_type());
    if (!bank_buffer_) {
        throw std::runtime_error("Cannot place the routed banks");
    }
    for (ggml_tensor *bank : tensors) {
        store_->add_bank(bank, offsets.at(ggml_get_name(bank)));
    }
    store_->finalize(static_cast<int>(experts_used), 1e-6f);
    store_->set_decode_phase(true);

    // A CPU backend with a persistent pool: a request is one row's few experts, too short for new threads each time.
    cpu_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu_) {
        throw std::runtime_error("CPU backend unavailable");
    }
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
    const auto new_pool = reinterpret_cast<decltype(&ggml_threadpool_new)>(ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new"));
    free_pool_ = reinterpret_cast<decltype(free_pool_)>(ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free"));
    const auto set_pool = reinterpret_cast<void (*)(ggml_backend_t, ggml_threadpool_t)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool"));
    const auto set_threads = reinterpret_cast<void (*)(ggml_backend_t, int)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    if (!new_pool || !free_pool_ || !set_pool || !set_threads) {
        throw std::runtime_error("The CPU backend does not export its thread pool");
    }
    set_threads(cpu_, threads_);
    auto pool_params = ggml_threadpool_params_default(threads_);
    pool_params.poll = 50;
    pool_ = new_pool(&pool_params);
    if (!pool_) {
        throw std::runtime_error("Cannot create the expert thread pool");
    }
    set_pool(cpu_, pool_);
    arena_.resize(16u << 20);
    if (options.value("gpu", false)) {
        setup_gpu(options);
    }
    load_ms_ = since(start);
}

void ExpertServer::setup_gpu(const Json &options) {
    ggml_backend_dev_t device = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !device; ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            device = ggml_backend_dev_get(i);
        }
    }
    if (!device) {
        throw std::runtime_error("gpu: no GPU device (a build without the CUDA backend, or no GPU)");
    }
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(device, &free, &total);
    // The graph's buffers and CUDA's own allocations stay free.
    const uint64_t keep = static_cast<uint64_t>(option(options, "gpu_keep_mib", 512, 128, 1 << 20)) << 20;
    uint64_t per_slot = 0; // one expert in every layer
    int experts = 0;
    for (const auto &banks : layers_) {
        if (banks.down) {
            per_slot += banks.gate->nb[2] + banks.up->nb[2] + banks.down->nb[2];
            experts = std::max(experts, static_cast<int>(banks.down->ne[2]));
        }
    }
    const int slots = free > keep && per_slot ? static_cast<int>(std::min<uint64_t>((free - keep) / per_slot, experts)) : 0;
    if (slots < 16) {
        throw std::runtime_error("gpu: " + std::to_string(free >> 20) + " MiB free on the GPU, too little for expert slots");
    }
    gpu_ = ggml_backend_dev_init(device, nullptr);
    if (!gpu_) {
        throw std::runtime_error("gpu: cannot initialize the device");
    }
    gpu_name_ = ggml_backend_dev_description(device);
    gpu_meta_ = ggml_init({ggml_tensor_overhead() * 3 * layers_.size(), nullptr, /*no_alloc =*/true});
    gpu_layers_.resize(layers_.size());
    for (size_t layer = 0; layer < layers_.size(); ++layer) {
        const Banks &banks = layers_[layer];
        if (!banks.down) {
            continue;
        }
        auto &gpu = gpu_layers_[layer];
        const auto slot_bank = [&](const ggml_tensor *bank) {
            return ggml_new_tensor_3d(gpu_meta_, bank->type, bank->ne[0], bank->ne[1], slots);
        };
        gpu.gate = slot_bank(banks.gate);
        gpu.up = slot_bank(banks.up);
        gpu.down = slot_bank(banks.down);
        gpu.slot_of.assign(static_cast<size_t>(banks.down->ne[2]), -1);
        gpu.expert_in.assign(static_cast<size_t>(slots), -1);
        gpu.used.assign(static_cast<size_t>(slots), 0);
    }
    ggml_backend_buffer_type_t type = ggml_backend_get_default_buffer_type(gpu_);
    gpu_buffer_ = ggml_backend_alloc_ctx_tensors_from_buft(gpu_meta_, type);
    gpu_alloc_ = ggml_gallocr_new(type);
    if (!gpu_buffer_ || !gpu_alloc_) {
        throw std::runtime_error("gpu: cannot allocate the expert slots");
    }
    // A row's misses plus the predicted experts copied after its reply; 256-byte aligned entries.
    for (const auto &banks : layers_) {
        if (banks.down) {
            staging_stride_ = std::max<size_t>(staging_stride_, (banks.gate->nb[2] + banks.up->nb[2] + banks.down->nb[2] + 767) / 256 * 256);
        }
    }
    staging_entries_ = 32;
    ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(device);
    staging_ = host ? ggml_backend_buft_alloc_buffer(host, staging_stride_ * staging_entries_) : nullptr;
    if (!staging_) {
        throw std::runtime_error("gpu: cannot allocate pinned staging memory");
    }
    staging_base_ = static_cast<uint8_t *>(ggml_backend_buffer_get_base(staging_));
    gpu_slots_ = slots;
}

ExpertServer::~ExpertServer() {
    if (gpu_) {
        ggml_backend_synchronize(gpu_); // no copy from the staging ring may still be running
    }
    if (staging_) {
        ggml_backend_buffer_free(staging_);
    }
    if (gpu_alloc_) {
        ggml_gallocr_free(gpu_alloc_);
    }
    if (gpu_buffer_) {
        ggml_backend_buffer_free(gpu_buffer_);
    }
    if (gpu_meta_) {
        ggml_free(gpu_meta_);
    }
    if (gpu_) {
        ggml_backend_free(gpu_);
    }
    if (cpu_) {
        ggml_backend_free(cpu_);
    }
    if (pool_ && free_pool_) {
        free_pool_(pool_);
    }
    if (bank_buffer_) {
        ggml_backend_buffer_free(bank_buffer_);
    }
    store_.reset();
    if (banks_) {
        ggml_free(banks_);
    }
    if (shapes_) {
        ggml_free(shapes_);
    }
}

void ExpertServer::compute(int layer, const int32_t *experts, const float *weights, int count, const float *input,
                           float *out) {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()) || !layers_[static_cast<size_t>(layer)].down || count < 1 ||
        count > 64) {
        throw std::invalid_argument("No routed experts to compute at this layer");
    }
    const auto start = Clock::now();
    const Banks &banks = layers_[static_cast<size_t>(layer)];
    for (int i = 0; i < count; ++i) {
        if (experts[i] < 0 || experts[i] >= banks.down->ne[2]) {
            throw std::invalid_argument("Expert out of range");
        }
    }
    if (!store_->load_selection(layer, experts, count)) {
        throw std::runtime_error(store_->error());
    }
    if (gpu_) {
        compute_gpu(layer, experts, weights, count, input, out);
        ++rows_;
        experts_ += static_cast<uint64_t>(count);
        compute_ms_ += since(start);
        return;
    }
    // Weight views point at the store's resident experts (expert_data waits for a read); the rest lives in the arena.
    struct Free {
        void operator()(ggml_context *ctx) const { ggml_free(ctx); }
    };
    std::unique_ptr<ggml_context, Free> views(ggml_init({ggml_tensor_overhead() * 3 * static_cast<size_t>(count), nullptr, true}));
    std::unique_ptr<ggml_context, Free> ctx(ggml_init({arena_.size(), arena_.data(), false}));
    ggml_tensor *x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, static_cast<int64_t>(width_));
    std::memcpy(x->data, input, width_ * sizeof(float));
    ggml_tensor *sum = nullptr;
    for (int i = 0; i < count; ++i) {
        const auto view = [&](const ggml_tensor *bank) {
            ggml_tensor *weight = ggml_new_tensor_2d(views.get(), bank->type, bank->ne[0], bank->ne[1]);
            weight->data = const_cast<void *>(store_->expert_data(bank, experts[i]));
            return weight;
        };
        ggml_tensor *gate = ggml_mul_mat(ctx.get(), view(banks.gate), x);
        ggml_tensor *up = ggml_mul_mat(ctx.get(), view(banks.up), x);
        ggml_tensor *y = ggml_mul_mat(ctx.get(), view(banks.down), ggml_swiglu_split(ctx.get(), gate, up));
        y = ggml_scale(ctx.get(), y, weights[i]);
        sum = sum ? ggml_add(ctx.get(), sum, y) : y;
    }
    if (store_->aborted()) {
        throw std::runtime_error(store_->error());
    }
    ggml_cgraph *graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, sum);
    if (ggml_backend_graph_compute(cpu_, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("Expert computation failed");
    }
    std::memcpy(out, sum->data, width_ * sizeof(float));
    ++rows_;
    experts_ += static_cast<uint64_t>(count);
    compute_ms_ += since(start);
}

void ExpertServer::compute_gpu(int layer, const int32_t *experts, const float *weights, int count, const float *input,
                               float *out) {
    GpuLayer &gpu = gpu_layers_[static_cast<size_t>(layer)];
    slot_ids_.resize(static_cast<size_t>(count));
    // The previous row's background copies have finished with the staging ring.
    ggml_backend_synchronize(gpu_);
    staging_next_ = 0;
    ++gpu_clock_;
    // The row's own slots are marked used first, so none of its experts is evicted for another.
    for (int i = 0; i < count; ++i) {
        if (const int slot = gpu.slot_of[experts[i]]; slot >= 0) {
            gpu.used[slot] = gpu_clock_;
        }
    }
    const auto upload_start = Clock::now();
    for (int i = 0; i < count; ++i) {
        int slot = gpu.slot_of[experts[i]];
        if (slot >= 0) {
            ++gpu_hits_;
        } else {
            slot = take_slot(gpu);
            upload(static_cast<size_t>(layer), experts[i], slot);
            ++gpu_misses_;
        }
        gpu.used[slot] = gpu_clock_;
        slot_ids_[static_cast<size_t>(i)] = slot;
    }
    upload_ms_ += since(upload_start);

    struct Free {
        void operator()(ggml_context *ctx) const { ggml_free(ctx); }
    };
    std::unique_ptr<ggml_context, Free> ctx(
        ggml_init({ggml_tensor_overhead() * (16 + 2 * static_cast<size_t>(count)) + ggml_graph_overhead(), nullptr, true}));
    ggml_tensor *x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, static_cast<int64_t>(width_), 1, 1);
    ggml_tensor *ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, count, 1);
    ggml_tensor *w = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, count, 1);
    ggml_set_input(x);
    ggml_set_input(ids);
    ggml_set_input(w);
    ggml_tensor *gate = ggml_mul_mat_id(ctx.get(), gpu.gate, x, ids);
    ggml_tensor *up = ggml_mul_mat_id(ctx.get(), gpu.up, x, ids);
    ggml_tensor *y = ggml_mul_mat_id(ctx.get(), gpu.down, ggml_swiglu_split(ctx.get(), gate, up), ids);
    y = ggml_mul(ctx.get(), y, w);
    ggml_tensor *sum = ggml_cont(ctx.get(), ggml_view_2d(ctx.get(), y, y->ne[0], 1, y->nb[1], 0));
    for (int i = 1; i < count; ++i) {
        sum = ggml_add(ctx.get(), sum, ggml_view_2d(ctx.get(), y, y->ne[0], 1, y->nb[1], static_cast<size_t>(i) * y->nb[1]));
    }
    ggml_set_output(sum);
    ggml_cgraph *graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, sum);
    if (!ggml_gallocr_alloc_graph(gpu_alloc_, graph)) {
        throw std::runtime_error("gpu: cannot allocate the expert graph");
    }
    ggml_backend_tensor_set(x, input, 0, width_ * sizeof(float));
    ggml_backend_tensor_set(ids, slot_ids_.data(), 0, slot_ids_.size() * sizeof(int32_t));
    ggml_backend_tensor_set(w, weights, 0, static_cast<size_t>(count) * sizeof(float));
    if (ggml_backend_graph_compute(gpu_, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("gpu: expert computation failed");
    }
    ggml_backend_tensor_get(sum, out, 0, width_ * sizeof(float));
}

int ExpertServer::take_slot(GpuLayer &gpu) {
    const int slot = static_cast<int>(std::min_element(gpu.used.begin(), gpu.used.end()) - gpu.used.begin());
    if (gpu.expert_in[slot] >= 0) {
        gpu.slot_of[gpu.expert_in[slot]] = -1;
        gpu.expert_in[slot] = -1;
    }
    return slot;
}

void ExpertServer::upload(size_t layer, int expert, int slot) {
    if (staging_next_ == staging_entries_) {
        ggml_backend_synchronize(gpu_); // every staged copy has landed; the ring starts over
        staging_next_ = 0;
    }
    const Banks &banks = layers_[layer];
    GpuLayer &gpu = gpu_layers_[layer];
    uint8_t *stage = staging_base_ + staging_next_++ * staging_stride_;
    const std::pair<const ggml_tensor *, ggml_tensor *> pairs[] = {{banks.gate, gpu.gate}, {banks.up, gpu.up}, {banks.down, gpu.down}};
    for (const auto &[bank, slots] : pairs) {
        // Waits for the store's read of the expert.
        const void *bytes = store_->expert_data(bank, expert);
        if (store_->aborted()) {
            throw std::runtime_error(store_->error());
        }
        std::memcpy(stage, bytes, bank->nb[2]);
        ggml_backend_tensor_set_async(gpu_, slots, stage, static_cast<size_t>(slot) * bank->nb[2], bank->nb[2]);
        stage += (bank->nb[2] + 255) / 256 * 256;
    }
    gpu.slot_of[expert] = slot;
    gpu.expert_in[slot] = expert;
}

void ExpertServer::hint(int layer, const int32_t *experts, int count) {
    ++hints_;
    store_->prefetch_hint(layer, experts, count);
    if (gpu_ && layer >= 0 && layer < static_cast<int>(gpu_layers_.size()) && layers_[static_cast<size_t>(layer)].down) {
        for (int i = 0; i < count; ++i) {
            if (experts[i] >= 0 && experts[i] < static_cast<int>(gpu_layers_[static_cast<size_t>(layer)].slot_of.size()) &&
                gpu_layers_[static_cast<size_t>(layer)].slot_of[experts[i]] < 0) {
                wanted_.emplace_back(layer, experts[i]);
            }
        }
        // Only the latest predictions matter: older ones were for rows already served.
        if (wanted_.size() > 64) {
            wanted_.erase(wanted_.begin(), wanted_.end() - 64);
        }
    }
}

void ExpertServer::background() {
    if (!gpu_ || wanted_.empty()) {
        return;
    }
    const auto start = Clock::now();
    std::vector<std::pair<int, int>> waiting;
    for (const auto &[layer, expert] : wanted_) {
        const Banks &banks = layers_[static_cast<size_t>(layer)];
        GpuLayer &gpu = gpu_layers_[static_cast<size_t>(layer)];
        if (gpu.slot_of[expert] >= 0) {
            continue;
        }
        // Only experts already in memory: a read still running is copied on a later pass, or by its row.
        if (!store_->resident(banks.gate, expert) || !store_->resident(banks.up, expert) || !store_->resident(banks.down, expert)) {
            waiting.emplace_back(layer, expert);
            continue;
        }
        if (staging_next_ == staging_entries_) {
            waiting.emplace_back(layer, expert);
            continue; // the next row resets the ring
        }
        const int slot = take_slot(gpu);
        upload(static_cast<size_t>(layer), expert, slot);
        gpu.used[slot] = gpu_clock_;
        ++gpu_prefetched_;
    }
    wanted_.swap(waiting);
    upload_ms_ += since(start);
}

Json ExpertServer::info() const {
    return {{"layers", layers_.size()}, {"width", width_}, {"threads", threads_}, {"load_ms", load_ms_},
            {"gpu", gpu_ ? Json{{"device", gpu_name_}, {"slots_per_layer", gpu_slots_}} : Json(nullptr)},
            {"expert_streaming", store_->configuration()}};
}

Json ExpertServer::statistics() const {
    return {{"rows", rows_}, {"experts", experts_}, {"hints", hints_}, {"compute_ms", compute_ms_},
            {"gpu", gpu_ ? Json{{"hits", gpu_hits_}, {"misses", gpu_misses_}, {"prefetched", gpu_prefetched_},
                                {"upload_ms", upload_ms_}} : Json(nullptr)},
            {"expert_cache", store_->statistics()}};
}
} // namespace eqt
