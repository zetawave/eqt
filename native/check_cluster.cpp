// Layer windows against the whole model: a model split across engines in one process must decode exactly as the
// whole model does (same kernels, same batch shapes per layer), so token IDs and every pre-sampling logit vector are
// compared bit for bit. No network: what a cluster's nodes compute, without the link between them.
#include "engine.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using eqt::Json;
namespace {
void step(const std::string &what) {
    std::cerr << "[eqt-cluster-check] " << what << std::endl;
}
void require(bool condition, const std::string &message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// The stages after the coordinator's window, as engines of this process.
class LocalPipeline : public eqt::Pipeline {
  public:
    explicit LocalPipeline(std::vector<std::unique_ptr<eqt::Engine>> stages) : stages_(std::move(stages)) {}

    bool begin(const eqt::Json &sampling, int reused) override {
        cancelled_ = false;
        bool all = true;
        for (auto &stage : stages_) {
            stage->prepare();
            all = stage->stage_begin(sampling, reused) && all;
        }
        return all;
    }

    Output forward(int position, const eqt::llama_token_id *tokens, int count, const float *streams, size_t width,
                   bool decode, bool sample, bool hash_logits) override {
        const float *current = streams;
        Output output;
        for (size_t i = 0; i < stages_.size(); ++i) {
            require(stages_[i]->stage_width() == width, "stage width differs from the coordinator's");
            const bool last = i + 1 == stages_.size();
            eqt::Engine::StageStep step;
            step.position = position;
            step.tokens = tokens;
            step.count = count;
            step.streams = current;
            step.decode = decode;
            step.sample = last && sample;
            step.hash_logits = last && hash_logits;
            try {
                const auto result = stages_[i]->stage_forward(step);
                current = result.streams;
                if (last) {
                    output.token = result.token;
                    output.logits_sha256 = result.logits_sha256;
                }
            } catch (const std::exception &) {
                if (cancelled_) {
                    return {}; // the coordinator reports the request as cancelled
                }
                throw;
            }
        }
        return output;
    }

    void cancel() override {
        cancelled_ = true;
        for (auto &stage : stages_) {
            stage->cancel();
        }
    }

    eqt::Json statistics() const override { return eqt::Json::array(); }

  private:
    std::vector<std::unique_ptr<eqt::Engine>> stages_;
    std::atomic_bool cancelled_{false};
};

struct Split {
    std::string name;
    std::vector<std::pair<int, int>> windows; // the first is the coordinator's
};

eqt::Json windowed(const eqt::Json &options, std::pair<int, int> window) {
    auto result = options;
    result["layer_window"] = {{"begin", window.first}, {"end", window.second}};
    return result;
}

void same(const std::string &name, const eqt::Json &reference, const eqt::Json &actual, bool hashes) {
    require(reference.at("token_ids") == actual.at("token_ids"), name + ": token IDs differ");
    if (hashes) {
        require(reference.at("diagnostic_logits_sha256") == actual.at("diagnostic_logits_sha256"),
                name + ": pre-sampling logits differ");
    }
    require(reference.at("reused_prompt_tokens") == actual.at("reused_prompt_tokens"), name + ": prompt reuse differs");
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 4) {
        std::cerr << "Usage: eqt-cluster-check MODEL.gguf REQUEST.json RESULT.json\n";
        return 2;
    }
    try {
        std::ifstream input(argv[2]);
        auto request = eqt::Json::parse(input);
        request["max_tokens"] = 24;
        request["temperature"] = 0;
        request["ignore_eos"] = false;
        request["diagnostic_logits_hash"] = true;
        auto conversation_base = request;
        const auto base_options = request.value("load", eqt::Json::object());
        auto streamed_options = base_options;
        streamed_options.update({{"mmap", false}, {"expert_streaming", true}, {"expert_cache_mib", 1}, {"io_threads", 2},
                                 {"prefetch", true}, {"speculative_pool", true}, {"lookahead_layers", 2},
                                 {"read_priority", true}, {"prefetch_inflight", 2}});
        // EQT_CLUSTER_STREAMED replaces the streamed options (JSON), to isolate one store feature at a time.
        if (const char *override_options = std::getenv("EQT_CLUSTER_STREAMED"); override_options && *override_options) {
            streamed_options = base_options;
            streamed_options.update(eqt::Json::parse(override_options));
        }
        std::vector<std::pair<std::string, eqt::Json>> modes = {{"resident", base_options}, {"streamed", streamed_options}};
        if (const char *only = std::getenv("EQT_CLUSTER_MODE"); only && *only) {
            std::erase_if(modes, [&](const auto &mode) { return mode.first != only; });
        }

        eqt::Engine probe;
        probe.prepare();
        const int layers = probe.load(argv[1], base_options).at("decoder_blocks").get<int>();
        probe.unload();
        require(layers >= 4, "The fixture needs at least four layers");
        // Windows with and without the PLE layer (1), with only recurrent layers, and an attention layer alone.
        const std::vector<Split> splits = {
            {"two_stages", {{0, 2}, {2, layers}}},
            {"ple_in_the_middle", {{0, 1}, {1, layers / 2 + 1}, {layers / 2 + 1, layers}}},
            {"one_layer_stages", {{0, layers - 3}, {layers - 3, layers - 2}, {layers - 2, layers - 1}, {layers - 1, layers}}},
        };

        auto outcomes = eqt::Json::array();
        for (const auto &[mode, options] : modes) {
            step(mode + ": whole model");
            eqt::Engine whole;
            whole.prepare();
            whole.load(argv[1], options);
            const auto reference = whole.generate(request);
            require(reference.at("generated_tokens").get<int>() > 0, "Empty fixture generation");
            auto conversation = conversation_base;
            conversation["messages"].push_back({{"role", "assistant"}, {"content", reference.at("text")}});
            conversation["messages"].push_back({{"role", "user"}, {"content", "Summarize that answer in English."}});
            const auto conversation_reference = whole.generate(conversation);
            auto sampled = request;
            sampled.erase("diagnostic_logits_hash");
            sampled["temperature"] = 0.7;
            sampled["seed"] = 42;
            sampled["prompt_cache"] = false;
            const auto sampled_reference = whole.generate(sampled);
            whole.unload();

            // The CPU backend has one expert-address hook per process, so at most one engine streams at a time: in the
            // streamed mode each window takes its turn as the streamed one, the others resident.
            for (const auto &split : splits) {
                const size_t variants = mode == "streamed" ? split.windows.size() : 1;
                for (size_t streamed = 0; streamed < variants; ++streamed) {
                    const std::string name = mode + "/" + split.name + (mode == "streamed" ? "/window" + std::to_string(streamed) : "");
                    const auto options_of = [&](size_t window) { return mode == "streamed" && window != streamed ? base_options : options; };
                    step(name + ": load");
                    eqt::Engine coordinator;
                    coordinator.prepare();
                    const auto configuration = coordinator.load(argv[1], windowed(options_of(0), split.windows.front()));
                    require(!configuration.at("layer_window").at("output_head").get<bool>(), name + ": coordinator holds the head");
                    std::vector<std::unique_ptr<eqt::Engine>> stages;
                    for (size_t i = 1; i < split.windows.size(); ++i) {
                        auto stage = std::make_unique<eqt::Engine>();
                        stage->prepare();
                        stage->load(argv[1], windowed(options_of(i), split.windows[i]));
                        stages.push_back(std::move(stage));
                    }
                    coordinator.set_pipeline(std::make_shared<LocalPipeline>(std::move(stages)));

                    step(name + ": requests");
                    same(name + " first request", reference, coordinator.generate(request), true);
                    const auto continued = coordinator.generate(conversation);
                    same(name + " conversation", conversation_reference, continued, true);
                    require(continued.at("reused_prompt_tokens").get<int>() > 0 || conversation_reference.at("reused_prompt_tokens") == 0,
                            name + ": the conversation did not reuse the prefix");

                    int pieces = 0;
                    auto long_request = request;
                    long_request["ignore_eos"] = true;
                    const auto interrupted = coordinator.generate(long_request, [&](const std::string &) {
                        if (++pieces == 3) {
                            coordinator.cancel();
                        }
                    });
                    require(interrupted.at("termination") == "cancelled" && interrupted.at("generated_tokens") == 3,
                            name + ": cancellation did not stop at the decode boundary");
                    coordinator.prepare();
                    same(name + " after cancellation", reference, coordinator.generate(request), true);
                    same(name + " seeded sampling", sampled_reference, coordinator.generate(sampled), false);
                    outcomes.push_back({{"case", name},
                                        {"windows", split.windows},
                                        {"streamed_window", mode == "streamed" ? Json(streamed) : Json(nullptr)},
                                        {"generated_tokens", reference.at("generated_tokens")},
                                        {"conversation_reused_tokens", continued.at("reused_prompt_tokens")},
                                        {"bitwise_equal", true},
                                        {"passed", true}});
                    coordinator.unload();
                }
            }
        }

        std::ofstream output(argv[3]);
        output << eqt::Json({{"outcomes", outcomes},
                             {"scope", "Layer windows in one process against the whole model, resident and with one streamed window at a time: "
                                       "greedy logits (SHA-256 per position) and tokens, prefix reuse, cancellation "
                                       "recovery and seeded sampling; no network"}})
                      .dump(2)
               << '\n';
        output.close();
        require(static_cast<bool>(output), "Cannot write check result");
        std::cout << "PASS: " << outcomes.size() << " split checks\n";
    } catch (const std::exception &error) {
        std::cerr << "eqt-cluster-check: " << error.what() << '\n';
        return 1;
    }
}
