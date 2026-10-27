#include "cluster.h"
#include "engine.h"
#include <filesystem>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) {
    if (argc != 4) {
        std::cerr << "Usage: eqt-bench MODEL.gguf REQUEST.json RESULT.json\n";
        return 2;
    }
    try {
        std::ifstream input(argv[2]);
        if (!input) {
            throw std::runtime_error("Cannot open request");
        }
        const auto request = eqt::Json::parse(input);
        const double sustained_seconds = request.value("sustained_seconds", 0.0);
        if (!std::isfinite(sustained_seconds) || sustained_seconds < 0 || sustained_seconds > 86400) {
            throw std::invalid_argument("sustained_seconds must be in 0..86400");
        }
        if (sustained_seconds > 0) {
            if (!request.contains("sequence") || !request.at("sequence").is_array() || request.at("sequence").empty()) {
                throw std::invalid_argument("Sustained runs require a nonempty sequence");
            }
            for (const auto &step : request.at("sequence")) {
                if (step.value("ignore_eos", false)) {
                    throw std::invalid_argument("Sustained runs require natural EOS");
                }
                if (step.value("max_tokens", 0) <= 0) {
                    throw std::invalid_argument("Sustained requests require a positive max_tokens safety limit");
                }
            }
        }
        eqt::Engine engine;
        engine.prepare();
        auto load = request.value("load", eqt::Json::object());
        std::shared_ptr<eqt::cluster::ExpertPeers> expert_peers;
        eqt::Json expert_links = nullptr;
        if (request.contains("cluster")) {
            // The model split across paired devices: this device runs layers [0, first stage's begin); each stage
            // names a node by its pairing URI the first time and by its id afterwards (kept in the state directory).
            namespace cluster = eqt::cluster;
            const auto &plan = request.at("cluster");
            const std::filesystem::path state = plan.value("state", std::string("equity-coordinator"));
            const auto identity = cluster::Identity::load_or_create((state / "identity.key").string());
            const std::string self_name = plan.value("name", std::string("Equity coordinator"));
            eqt::Json known = eqt::Json::object();
            if (std::ifstream file(state / "nodes.json"); file) {
                known = eqt::Json::parse(file);
            }
            const auto resolve = [&](const eqt::Json &entry) {
                cluster::Peer peer;
                if (entry.contains("pair_uri")) {
                    peer = cluster::pair(identity, self_name, cluster::PairingOffer::parse(entry.at("pair_uri").get<std::string>()));
                    cluster::Identity view;
                    view.public_key = peer.key;
                    known[view.id()] = peer.to_json();
                    std::ofstream(state / "nodes.json", std::ios::trunc) << known.dump(2);
                    std::cerr << "Paired " << peer.name << " (" << view.id() << ")" << std::endl;
                } else {
                    peer = cluster::Peer::from_json(known.at(entry.at("node_id").get<std::string>()));
                }
                return peer;
            };
            const std::string sha = plan.value("model_sha256", load.value("model_sha256", std::string()));
            if (sha.size() != 64) {
                throw std::invalid_argument("cluster.model_sha256 names the model the nodes load");
            }
            const auto progress = [](const eqt::Json &event) { std::cerr << event.dump() << std::endl; };
            if (plan.contains("experts")) {
                // Expert parallelism: this device runs every layer; each helper computes its share of every
                // decoded row's experts ("share").
                std::vector<cluster::ExpertPeers::Helper> helpers;
                for (const auto &entry : plan.at("experts")) {
                    helpers.push_back({resolve(entry), entry.at("share").get<double>(), plan.value("node_options", eqt::Json::object())});
                }
                load["expert_parallel"] = true;
                const auto info = engine.load(argv[1], load);
                expert_peers = std::make_shared<cluster::ExpertPeers>(identity, self_name, sha, std::move(helpers),
                                                                      info.at("expert_parallel").value("weights_scale", 0.0), progress);
                expert_peers->wait();
                expert_links = expert_peers->measure_links(
                    plan.value("link_samples", 200), info.at("embedding_size").get<size_t>() * sizeof(float));
                std::cerr << expert_links.dump() << std::endl;
                engine.set_remote_experts(expert_peers);
            }
            std::vector<cluster::RemotePipeline::Stage> stages;
            for (const auto &stage : plan.value("stages", eqt::Json::array())) {
                const cluster::Peer peer = resolve(stage);
                auto options = plan.value("node_options", eqt::Json::object());
                for (const char *key : {"context", "batch"}) {
                    if (load.contains(key) && !options.contains(key)) {
                        options[key] = load.at(key);
                    }
                }
                options["kv_on_storage"] = load.contains("kv_file_dir");
                stages.push_back({peer, stage.at("window").at(0).get<int>(), stage.at("window").at(1).get<int>(), options});
            }
            for (size_t i = 1; i < stages.size(); ++i) {
                if (stages[i].begin != stages[i - 1].end) {
                    throw std::invalid_argument("Cluster stages must cover consecutive layers");
                }
            }
            if (!stages.empty()) {
                if (expert_peers) {
                    throw std::invalid_argument("A cluster request uses stages or experts, not both");
                }
                load["layer_window"] = {{"begin", 0}, {"end", stages.front().begin}};
                auto pipeline = std::make_shared<cluster::RemotePipeline>(identity, self_name, sha, std::move(stages), progress);
                engine.load(argv[1], load);
                pipeline->wait();
                engine.set_pipeline(pipeline);
            } else if (!expert_peers) {
                throw std::invalid_argument("A cluster request names stages or experts");
            }
        } else {
            engine.load(argv[1], load);
        }
        const auto emit = [](const std::string &piece) { std::cout << piece << std::flush; };
        // "sequence": requests run one after another on the same loaded model; the result holds them in order.
        eqt::Json result;
        if (request.contains("sequence")) {
            result = {{"results", eqt::Json::array()}};
            const auto start = std::chrono::steady_clock::now();
            double elapsed = 0;
            size_t index = 0;
            do {
                for (const auto &step : request.at("sequence")) {
                    auto entry = engine.generate(step, emit);
                    entry["sequence_index"] = index++ % request.at("sequence").size();
                    elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                    entry["sequence_elapsed_seconds"] = elapsed;
                    result["results"].push_back(std::move(entry));
                    std::cout << '\n';
                    if (sustained_seconds > 0 && elapsed >= sustained_seconds) {
                        break;
                    }
                }
            } while (sustained_seconds > 0 && elapsed < sustained_seconds);
            result["sequence_wall_seconds"] = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count();
            result["sustained_seconds_requested"] = sustained_seconds;
            result["configuration"] = result["results"].empty() ? eqt::Json(nullptr)
                : result["results"].front().at("configuration");
        } else {
            result = engine.generate(request, emit);
        }
        if (expert_peers) {
            result["expert_parallel"] = {{"links", expert_links}, {"peers", expert_peers->statistics()}};
        }
        std::ofstream output(argv[3]);
        if (!output) {
            throw std::runtime_error("Cannot open result path");
        }
        output << result.dump(2, ' ', false, eqt::Json::error_handler_t::replace) << '\n';
        output.close();
        if (!output) {
            throw std::runtime_error("Result write failed");
        }
        std::cout << '\n';
    } catch (const std::exception &error) {
        std::cerr << "eqt: " << error.what() << '\n';
        return 1;
    }
}
