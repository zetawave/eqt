#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace eqt {
using Json = nlohmann::ordered_json;
using Emit = std::function<void(const std::string &)>;
using llama_token_id = int32_t; // llama_token, without including llama.h here

class ContextOverflowError : public std::invalid_argument {
  public:
    ContextOverflowError(int prompt, int output, int capacity)
        : std::invalid_argument("Prompt plus output exceeds context: the message needs " + std::to_string(prompt) +
                                " input tokens and " + std::to_string(output) + " output tokens, but the loaded context holds " +
                                std::to_string(capacity) + ". Increase the context or use a smaller attachment."),
          prompt_tokens(prompt), output_tokens(output), context_tokens(capacity) {}
    const int prompt_tokens;
    const int output_tokens;
    const int context_tokens;
};

// The layers after a coordinator's own layer window, run by other devices (cluster.h). The coordinator evaluates
// each batch in its window, then hands the residual streams on; the last stage holds the output head and samples.
class Pipeline {
  public:
    virtual ~Pipeline() = default;
    // Before a request is evaluated: the stages' states must hold exactly the first `reused` tokens the coordinator
    // keeps (0: every stage clears its state). False when a stage cannot continue them; the coordinator then
    // rebuilds from 0. `sampling` configures the last stage's sampler for this request.
    virtual bool begin(const Json &sampling, int reused) = 0;
    struct Output {
        llama_token_id token = -1; // the last row's sampled token when sampling was asked for
        std::string logits_sha256; // with hash_logits: SHA-256 of that row's pre-sampling logits
    };
    // One batch at consecutive positions from `position`: `streams` holds `count` rows of `width` floats. `decode`
    // marks the answer's tokens (after the prompt), `sample` the batches whose last row is sampled.
    virtual Output forward(int position, const llama_token_id *tokens, int count, const float *streams, size_t width,
                           bool decode, bool sample, bool hash_logits) = 0;
    // Safe from any thread while forward runs; the interrupted request leaves the stages' states invalid.
    virtual void cancel() = 0;
    // Per-stage timing and link statistics of the current load.
    virtual Json statistics() const = 0;
    // After a request: each stage's own counters (expert cache, memory), asked of the devices; null when unknown.
    virtual Json finish() { return nullptr; }
};

// Experts other devices compute for single-row selections (expert parallelism, cluster.h ExpertPeers). The
// coordinator's store skips them and computes them as zeros; as soon as a row's routing is known it hands their
// input to dispatch, and the graph adds collect's sum after the local experts'.
class RemoteExperts {
  public:
    virtual ~RemoteExperts() = default;
    virtual bool remote(int layer, int expert) const = 0;
    // `selected`: the row's whole selection (it normalizes the routing weights); `input` the experts' input (width
    // floats), `logits` the router's (n_expert floats).
    virtual void dispatch(int layer, const int32_t *selected, int count, const float *input, size_t width,
                          const float *logits, size_t n_expert) = 0;
    // Adds the remote experts' weighted sum for `layer` to `out`; false when a device failed (error() says why).
    virtual bool collect(int layer, float *out, size_t width) = 0;
    virtual std::string error() const = 0;
    // The lookahead's prediction for a later layer's single row (the store's predictor thread): the devices start
    // reading their experts of it before the row is dispatched.
    virtual void hint(int layer, const int *experts, size_t count) = 0;
};

class Engine {
  public:
    Engine();
    ~Engine();
    Engine(const Engine &) = delete;
    Engine &operator=(const Engine &) = delete;
    void prepare();
    void cancel();
    Json load(const std::string &path, const Json &options, const Emit &progress = {});
    Json generate(const Json &request, const Emit &emit = {});
    void unload();

    // Coordinator: the remote stages after this load's layer window (option layer_window ending before the last
    // layer). Set after load, cleared by unload; generate() then runs every batch through them.
    void set_pipeline(std::shared_ptr<Pipeline> pipeline);
    // Coordinator with expert parallelism (load option expert_parallel): other devices compute the experts `remote`
    // assigns them. Set after load while no request runs; cleared by unload.
    void set_remote_experts(std::shared_ptr<RemoteExperts> remote);

    // Cluster node: one stage of another device's request, in this load's layer window. stage_begin returns false
    // when this node's state does not hold exactly `reused` positions (Pipeline::begin).
    bool stage_begin(const Json &sampling, int reused);
    struct StageStep {
        int position = 0;
        const llama_token_id *tokens = nullptr;
        int count = 0;
        const float *streams = nullptr; // count rows of stage_width() floats; null for the window at layer 0
        bool decode = false;            // an answer token, after the prompt
        bool sample = false;            // the window holds the output head: sample the last row
        bool hash_logits = false;
    };
    struct StageResult {
        const float *streams = nullptr; // count rows of stage_width() floats, valid until the next call; null at the head
        llama_token_id token = -1;
        std::string logits_sha256;
        double compute_ms = 0;
    };
    StageResult stage_forward(const StageStep &step);
    size_t stage_width() const;
    // The current request's expert-cache counters and this process's memory.
    Json stage_statistics() const;

  private:
    struct State;
    std::unique_ptr<State> state_;
    std::atomic_bool cancelled_{false};
    // Read by cancel() on another thread; replaced only while no request runs.
    mutable std::mutex pipeline_mutex_;
    std::shared_ptr<Pipeline> pipeline_;
};

// Loads the CPU backend (a module chosen by CPU features on Android) and llama's logging, once per process.
void init_backends();
Json process_memory();
// The first GPU device (name and memory) of a build with a GPU backend for gpu_weights; null without one.
Json gpu_device();
// What layers [begin, end) of a GGUF hold, from its header: the shared weights a streamed load reads into memory
// (routed banks and the mapped embedding tables excluded; of them, the weights the expert lookahead reads), the
// routed expert bytes, and the model's layer count.
// end -1 means the last layer; the output head counts with a window that reaches it.
Json window_footprint(const std::string &path, int begin, int end);
std::string render_chat(const std::string &source, const Json &messages, bool thinking,
                        const std::string &bos, const std::string &eos);
} // namespace eqt
