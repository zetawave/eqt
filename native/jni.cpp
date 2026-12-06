#include "cluster.h"
#include "engine.h"
#include "pack_ops.h"
#include "steering.h"
#include <jni.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <mutex>

namespace {
eqt::Engine &runtime() {
    static eqt::Engine engine;
    return engine;
}
std::string utf8(JNIEnv *env, jbyteArray bytes) {
    const auto size = env->GetArrayLength(bytes);
    std::string value(size, '\0');
    env->GetByteArrayRegion(bytes, 0, size, reinterpret_cast<jbyte *>(value.data()));
    return value;
}
jbyteArray bytes(JNIEnv *env, const std::string &value) {
    auto result = env->NewByteArray(static_cast<jsize>(value.size()));
    if (result) {
        env->SetByteArrayRegion(result, 0, static_cast<jsize>(value.size()),
                                reinterpret_cast<const jbyte *>(value.data()));
    }
    return result;
}
void error(JNIEnv *env, const std::exception &e) {
    if (const auto *overflow = dynamic_cast<const eqt::ContextOverflowError *>(&e)) {
        const auto type = env->FindClass("org/equity/app/ContextOverflowException");
        if (!type) {
            return;
        }
        const auto constructor = env->GetMethodID(type, "<init>", "(III)V");
        if (!constructor) {
            return;
        }
        const auto exception = env->NewObject(type, constructor, overflow->prompt_tokens,
                                              overflow->output_tokens, overflow->context_tokens);
        if (exception) {
            env->Throw(static_cast<jthrowable>(exception));
        }
        return;
    }
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), e.what());
}

// A ByteSink the native side calls from threads Java did not start (cluster loads, node events). The global
// reference lives as long as the object; each call attaches the calling thread for its duration.
class Sink {
  public:
    Sink(JNIEnv *env, jobject callback) {
        env->GetJavaVM(&vm_);
        callback_ = env->NewGlobalRef(callback);
        method_ = env->GetMethodID(env->GetObjectClass(callback), "onBytes", "([B)V");
    }
    ~Sink() {
        JNIEnv *env = nullptr;
        const bool attached = attach(env);
        if (env) {
            env->DeleteGlobalRef(callback_);
        }
        if (attached) {
            vm_->DetachCurrentThread();
        }
    }
    Sink(const Sink &) = delete;
    Sink &operator=(const Sink &) = delete;
    void send(const std::string &text) {
        JNIEnv *env = nullptr;
        const bool attached = attach(env);
        if (env) {
            if (auto data = bytes(env, text)) {
                env->CallVoidMethod(callback_, method_, data);
                env->DeleteLocalRef(data);
            }
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
            }
        }
        if (attached) {
            vm_->DetachCurrentThread();
        }
    }

  private:
    bool attach(JNIEnv *&env) {
        if (vm_->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) == JNI_OK) {
            return false;
        }
        return vm_->AttachCurrentThread(&env, nullptr) == JNI_OK;
    }
    JavaVM *vm_ = nullptr;
    jobject callback_ = nullptr;
    jmethodID method_ = nullptr;
};

// The remote loads of a cluster load in progress, so a cancellation reaches the nodes too.
std::mutex loading_mutex;
std::shared_ptr<eqt::cluster::RemotePipeline> loading;

std::mutex node_mutex;
std::unique_ptr<eqt::cluster::NodeServer> node;
std::unique_ptr<Sink> node_events;

// Expert-pack operations run one at a time; packCancel reaches the running one from any thread.
std::mutex pack_mutex;
std::atomic<bool> pack_cancel{false};

eqt::cluster::Identity identity_in(const std::string &state) {
    return eqt::cluster::Identity::load_or_create((std::filesystem::path(state) / "identity.key").string());
}
} // namespace

extern "C" JNIEXPORT void JNICALL Java_org_equity_app_NativeBridge_prepare(JNIEnv *, jobject) {
    runtime().prepare();
}
extern "C" JNIEXPORT void JNICALL Java_org_equity_app_NativeBridge_cancel(JNIEnv *, jobject) {
    runtime().cancel();
    std::lock_guard lock(loading_mutex);
    if (loading) {
        loading->cancel();
    }
}
extern "C" JNIEXPORT void JNICALL Java_org_equity_app_NativeBridge_unload(JNIEnv *, jobject) {
    runtime().unload();
}
extern "C" JNIEXPORT jbyteArray JNICALL Java_org_equity_app_NativeBridge_inspectSteering(
    JNIEnv *env, jobject, jbyteArray path, jbyteArray metadata) {
    try {
        return bytes(env, eqt::read_steering(utf8(env, path), eqt::Json::parse(utf8(env, metadata))).metadata.dump());
    } catch (const std::exception &e) {
        if (!env->ExceptionCheck()) error(env, e);
        return nullptr;
    }
}
// Options may hold "cluster": {"state", "name", "model_sha256", "stages": [{"node": peer, "window": [b, e],
// "options": {...}}]}: this phone then loads layers [0, first stage's begin) while the nodes load theirs, and
// answers run through them. Cluster events reach the callback as JSON objects, load percentages as numbers.
extern "C" JNIEXPORT jbyteArray JNICALL Java_org_equity_app_NativeBridge_load(JNIEnv *env, jobject,
                                                                              jbyteArray path,
                                                                              jbyteArray options,
                                                                              jobject callback) {
    std::unique_ptr<Sink> sink;
    std::shared_ptr<eqt::cluster::RemotePipeline> pipeline;
    const auto clear_loading = [&] {
        std::lock_guard lock(loading_mutex);
        loading.reset();
    };
    try {
        const auto method = env->GetMethodID(env->GetObjectClass(callback), "onBytes", "([B)V");
        auto parsed = eqt::Json::parse(utf8(env, options));
        if (parsed.contains("cluster")) {
            const auto plan = parsed.at("cluster");
            parsed.erase("cluster");
            const auto self = identity_in(plan.at("state").get<std::string>());
            std::vector<eqt::cluster::RemotePipeline::Stage> stages;
            for (const auto &stage : plan.at("stages")) {
                stages.push_back({eqt::cluster::Peer::from_json(stage.at("node")), stage.at("window").at(0).get<int>(),
                                  stage.at("window").at(1).get<int>(), stage.value("options", eqt::Json::object())});
            }
            if (stages.empty()) {
                throw std::invalid_argument("A cluster load needs at least one node");
            }
            for (size_t i = 1; i < stages.size(); ++i) {
                if (stages[i].begin != stages[i - 1].end) {
                    throw std::invalid_argument("Cluster stages must cover consecutive layers");
                }
            }
            parsed["layer_window"] = {{"begin", 0}, {"end", stages.front().begin}};
            sink = std::make_unique<Sink>(env, callback);
            Sink *events = sink.get();
            pipeline = std::make_shared<eqt::cluster::RemotePipeline>(
                self, plan.value("name", std::string("Equity")), plan.at("model_sha256").get<std::string>(), std::move(stages),
                [events](const eqt::Json &event) { events->send(event.dump()); });
            std::lock_guard lock(loading_mutex);
            loading = pipeline;
        }
        auto result = runtime().load(utf8(env, path), parsed, [&](const std::string &s) {
            auto data = bytes(env, s);
            if (data) {
                env->CallVoidMethod(callback, method, data);
                env->DeleteLocalRef(data);
            }
            if (env->ExceptionCheck()) {
                runtime().cancel();
            }
        });
        if (pipeline) {
            try {
                pipeline->wait();
            } catch (...) {
                runtime().unload();
                throw;
            }
            runtime().set_pipeline(pipeline);
            result["cluster"] = pipeline->statistics();
        }
        clear_loading();
        pipeline.reset();
        sink.reset();
        return bytes(env, result.dump());
    } catch (const std::exception &e) {
        clear_loading();
        pipeline.reset(); // joins the remote loads before their event sink goes
        sink.reset();
        if (!env->ExceptionCheck()) {
            error(env, e);
        }
        return nullptr;
    }
}
extern "C" JNIEXPORT jbyteArray JNICALL Java_org_equity_app_NativeBridge_generate(JNIEnv *env, jobject,
                                                                                  jbyteArray request,
                                                                                  jobject callback) {
    try {
        const auto method = env->GetMethodID(env->GetObjectClass(callback), "onBytes", "([B)V");
        const auto result =
            runtime().generate(eqt::Json::parse(utf8(env, request)), [&](const std::string &s) {
                auto data = bytes(env, s);
                if (data) {
                    env->CallVoidMethod(callback, method, data);
                    env->DeleteLocalRef(data);
                }
                if (env->ExceptionCheck()) {
                    runtime().cancel();
                }
            });
        return bytes(env, result.dump(-1, ' ', false, eqt::Json::error_handler_t::replace));
    } catch (const std::exception &e) {
        if (!env->ExceptionCheck()) {
            error(env, e);
        }
        return nullptr;
    }
}

// This phone as a cluster node. config: {"state", "name", "port", "threads", "models": [{"sha256", "path",
// "expert_pack", "bytes"}], "device": {...}, "endpoints": [{"host", "port", "kind"}]}. Events reach `callback`.
extern "C" JNIEXPORT jbyteArray JNICALL Java_org_equity_app_NativeBridge_nodeStart(JNIEnv *env, jobject, jbyteArray config,
                                                                                   jobject callback) {
    try {
        const auto parsed = eqt::Json::parse(utf8(env, config));
        std::lock_guard lock(node_mutex);
        if (node) {
            node->stop();
            node.reset();
        }
        node_events = std::make_unique<Sink>(env, callback);
        eqt::cluster::NodeServer::Config settings;
        settings.state_dir = parsed.at("state").get<std::string>();
        settings.name = parsed.value("name", std::string("Equity"));
        settings.port = parsed.value("port", eqt::cluster::default_port);
        settings.threads = parsed.value("threads", 4);
        settings.device = parsed.value("device", eqt::Json::object());
        for (const auto &model : parsed.value("models", eqt::Json::array())) {
            settings.models.push_back({model.at("sha256").get<std::string>(), model.at("path").get<std::string>(),
                                       model.value("expert_pack", std::string()), model.value("bytes", uint64_t{0})});
        }
        for (const auto &endpoint : parsed.value("endpoints", eqt::Json::array())) {
            settings.endpoints.push_back({endpoint.at("host").get<std::string>(), endpoint.value("port", settings.port),
                                          endpoint.value("kind", std::string("wifi"))});
        }
        Sink *events = node_events.get();
        settings.on_event = [events](const eqt::Json &event) { events->send(event.dump()); };
        node = std::make_unique<eqt::cluster::NodeServer>(std::move(settings));
        node->start();
        return bytes(env, node->status().dump());
    } catch (const std::exception &e) {
        std::lock_guard lock(node_mutex);
        node.reset();
        node_events.reset();
        if (!env->ExceptionCheck()) {
            error(env, e);
        }
        return nullptr;
    }
}
extern "C" JNIEXPORT void JNICALL Java_org_equity_app_NativeBridge_nodeStop(JNIEnv *, jobject) {
    std::lock_guard lock(node_mutex);
    if (node) {
        node->stop();
        node.reset();
    }
    node_events.reset();
}
extern "C" JNIEXPORT jbyteArray JNICALL Java_org_equity_app_NativeBridge_nodeOffer(JNIEnv *env, jobject) {
    std::lock_guard lock(node_mutex);
    return node ? bytes(env, node->offer().uri()) : nullptr;
}
extern "C" JNIEXPORT jbyteArray JNICALL Java_org_equity_app_NativeBridge_nodeStatus(JNIEnv *env, jobject) {
    std::lock_guard lock(node_mutex);
    return bytes(env, node ? node->status().dump() : std::string("null"));
}
extern "C" JNIEXPORT void JNICALL Java_org_equity_app_NativeBridge_nodeForget(JNIEnv *env, jobject, jbyteArray id) {
    std::lock_guard lock(node_mutex);
    if (node) {
        node->forget(utf8(env, id));
    }
}

// Coordinator: pairs with a node from its scanned offer; returns {"peer": ..., "hello": ...}.
extern "C" JNIEXPORT jbyteArray JNICALL Java_org_equity_app_NativeBridge_clusterPair(JNIEnv *env, jobject, jbyteArray state,
                                                                                     jbyteArray name, jbyteArray uri) {
    try {
        eqt::Json hello;
        const auto peer = eqt::cluster::pair(identity_in(utf8(env, state)), utf8(env, name),
                                             eqt::cluster::PairingOffer::parse(utf8(env, uri)), &hello);
        eqt::cluster::Identity view;
        view.public_key = peer.key;
        return bytes(env, eqt::Json({{"id", view.id()}, {"peer", peer.to_json()}, {"hello", hello}}).dump());
    } catch (const std::exception &e) {
        if (!env->ExceptionCheck()) {
            error(env, e);
        }
        return nullptr;
    }
}
// Coordinator: reaches a paired node over each of its addresses; returns its hello and the measured latencies.
extern "C" JNIEXPORT jbyteArray JNICALL Java_org_equity_app_NativeBridge_clusterProbe(JNIEnv *env, jobject, jbyteArray state,
                                                                                      jbyteArray name, jbyteArray peer) {
    try {
        return bytes(env, eqt::cluster::probe(identity_in(utf8(env, state)), utf8(env, name),
                                              eqt::cluster::Peer::from_json(eqt::Json::parse(utf8(env, peer))))
                              .dump());
    } catch (const std::exception &e) {
        if (!env->ExceptionCheck()) {
            error(env, e);
        }
        return nullptr;
    }
}
extern "C" JNIEXPORT jbyteArray JNICALL Java_org_equity_app_NativeBridge_windowFootprint(JNIEnv *env, jobject, jbyteArray path,
                                                                                         jint begin, jint end) {
    try {
        return bytes(env, eqt::window_footprint(utf8(env, path), begin, end).dump());
    } catch (const std::exception &e) {
        if (!env->ExceptionCheck()) {
            error(env, e);
        }
        return nullptr;
    }
}

// Runs an expert-pack operation (build, move, unpack, verify, sha256; native/pack_ops.h) on the calling thread and
// returns its JSON. Progress reaches `progress` as {"done", "total", "layers_done", "layers"} at most four times a
// second and at every finished layer. A cancelled operation throws org.equity.app.PackCancelledException.
extern "C" JNIEXPORT jbyteArray JNICALL Java_org_equity_app_NativeBridge_packRun(JNIEnv *env, jobject, jbyteArray operation,
                                                                                 jbyteArray model, jbyteArray pack, jobject progress) {
    try {
        std::lock_guard lock(pack_mutex);
        pack_cancel.store(false);
        const std::string name = utf8(env, operation), model_path = utf8(env, model), pack_path = utf8(env, pack);
        Sink sink(env, progress);
        auto last = std::chrono::steady_clock::now() - std::chrono::seconds(1);
        int last_layers = -1;
        eqt::PackControl control;
        control.cancel = &pack_cancel;
        control.progress = [&](const eqt::PackProgress &state) {
            const auto now = std::chrono::steady_clock::now();
            if (state.layers_done == last_layers && now - last < std::chrono::milliseconds(250)) {
                return;
            }
            last = now;
            last_layers = state.layers_done;
            sink.send(eqt::Json{{"done", state.done_bytes}, {"total", state.total_bytes}, {"layers_done", state.layers_done},
                                {"layers", state.layers}}.dump());
        };
        std::string result;
        if (name == "build") {
            result = eqt::pack_build(model_path, pack_path, control);
        } else if (name == "move") {
            result = eqt::pack_move(model_path, pack_path, control);
        } else if (name == "unpack") {
            result = eqt::pack_unpack(model_path, pack_path, control);
        } else if (name == "verify") {
            result = eqt::pack_verify(model_path, pack_path, control);
        } else if (name == "sha256") {
            result = eqt::pack_sha256(model_path, pack_path, control);
        } else {
            throw std::invalid_argument("Unknown expert pack operation: " + name);
        }
        return bytes(env, result);
    } catch (const eqt::PackCancelled &e) {
        if (!env->ExceptionCheck()) {
            env->ThrowNew(env->FindClass("org/equity/app/PackCancelledException"), e.what());
        }
        return nullptr;
    } catch (const std::exception &e) {
        if (!env->ExceptionCheck()) {
            error(env, e);
        }
        return nullptr;
    }
}
extern "C" JNIEXPORT void JNICALL Java_org_equity_app_NativeBridge_packCancel(JNIEnv *, jobject) {
    pack_cancel.store(true);
}
extern "C" JNIEXPORT jbyteArray JNICALL Java_org_equity_app_NativeBridge_packStatus(JNIEnv *env, jobject, jbyteArray model,
                                                                                    jbyteArray pack) {
    try {
        return bytes(env, eqt::pack_status(utf8(env, model), utf8(env, pack)));
    } catch (const std::exception &e) {
        if (!env->ExceptionCheck()) {
            error(env, e);
        }
        return nullptr;
    }
}
