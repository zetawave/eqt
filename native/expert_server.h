#pragma once

#include "engine.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct ggml_backend;
struct ggml_backend_buffer;
struct ggml_context;
struct ggml_gallocr;
struct ggml_tensor;
struct ggml_threadpool;
struct gguf_context;

namespace eqt {
class ExpertStore;

// A device's share of another device's routed experts (expert parallelism, cluster.h ExpertPeers): a GGUF's routed
// banks in an expert store, without the rest of the model, and a CPU backend that computes the selected experts of
// one row at a time. The store installs no process-wide hooks, so an engine may share the process. With a GPU
// ("gpu"), slot banks in its memory keep each layer's most recently used experts, a cache above the store's, and
// the products run there.
class ExpertServer {
  public:
    // options: expert_cache_mib, threads, io_threads, demand_io_threads, direct_io, expert_pack, expert_pack_split,
    // coalesce_kib, coalesce_gap, gpu, gpu_keep_mib.
    ExpertServer(const std::string &path, const Json &options);
    ~ExpertServer();
    ExpertServer(const ExpertServer &) = delete;
    ExpertServer &operator=(const ExpertServer &) = delete;

    // out (width() floats) = sum over i of weights[i] * FFN of expert experts[i] at `layer`, applied to `input`.
    void compute(int layer, const int32_t *experts, const float *weights, int count, const float *input, float *out);
    // Experts the coordinator predicts for a later row at `layer`: read ahead, if the cache has room.
    void hint(int layer, const int32_t *experts, int count);
    // After a row's reply: with a GPU, predicted experts already in memory are copied into GPU slots while the
    // coordinator works, so their rows find them there.
    void background();
    size_t width() const { return width_; }
    Json info() const;
    Json statistics() const;

  private:
    struct Banks {
        const ggml_tensor *gate = nullptr, *up = nullptr, *down = nullptr;
    };
    struct GpuLayer {
        ggml_tensor *gate = nullptr, *up = nullptr, *down = nullptr; // [.., .., gpu_slots_]
        std::vector<int> slot_of;   // expert -> slot, -1 when not on the GPU
        std::vector<int> expert_in; // slot -> expert, -1 when empty
        std::vector<uint64_t> used; // slot -> last row (gpu_clock_)
    };
    void setup_gpu(const Json &options);
    void compute_gpu(int layer, const int32_t *experts, const float *weights, int count, const float *input, float *out);
    // Copies an expert into a GPU slot through the pinned staging ring, asynchronously on the GPU's stream.
    void upload(size_t layer, int expert, int slot);
    // The least recently used slot of a layer, freed of its expert.
    int take_slot(GpuLayer &gpu);
    std::atomic_bool cancelled_{false};
    std::unique_ptr<gguf_context, void (*)(gguf_context *)> meta_;
    ggml_context *shapes_ = nullptr;
    ggml_context *banks_ = nullptr;
    // Destroyed before the store, whose buffer type it comes from.
    ggml_backend_buffer *bank_buffer_ = nullptr;
    std::unique_ptr<ExpertStore> store_;
    std::vector<Banks> layers_;
    size_t width_ = 0;
    int threads_ = 4;
    ggml_backend *cpu_ = nullptr;
    ggml_threadpool *pool_ = nullptr;
    void (*free_pool_)(ggml_threadpool *) = nullptr;
    std::vector<uint8_t> arena_; // the per-row graph's tensors
    uint64_t rows_ = 0, experts_ = 0, hints_ = 0;
    double load_ms_ = 0, compute_ms_ = 0;
    ggml_backend *gpu_ = nullptr;
    ggml_context *gpu_meta_ = nullptr;
    ggml_backend_buffer *gpu_buffer_ = nullptr;
    ggml_gallocr *gpu_alloc_ = nullptr;
    std::vector<GpuLayer> gpu_layers_;
    std::vector<int32_t> slot_ids_;
    // Pinned host memory: experts are copied there, then to the GPU without the driver's pageable staging.
    ggml_backend_buffer *staging_ = nullptr;
    uint8_t *staging_base_ = nullptr;
    size_t staging_stride_ = 0, staging_entries_ = 0, staging_next_ = 0;
    std::vector<std::pair<int, int>> wanted_; // (layer, expert) predicted by hints, not yet on the GPU
    std::string gpu_name_;
    int gpu_slots_ = 0;
    uint64_t gpu_clock_ = 0, gpu_hits_ = 0, gpu_misses_ = 0, gpu_prefetched_ = 0;
    double upload_ms_ = 0;
};
} // namespace eqt
