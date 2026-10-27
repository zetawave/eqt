#pragma once

// Devices the owner pairs split one model by layer windows (engine.h, Pipeline): the coordinator runs its window
// and hands each batch's residual streams to the next device; the last one samples. Every link is TCP (Wi-Fi, USB
// tethering, or an adb reverse tunnel), mutually authenticated and encrypted end to end. Nothing leaves the paired
// devices: no discovery service, relay or account.
//
// Pairing: a node shows an offer (a QR code) with its public key, a one-time secret and its addresses. The
// coordinator that scans it proves the secret; both then keep each other's public key and a pairing key, and later
// sessions need no secret. Handshake (X25519, BLAKE2b, XChaCha20-Poly1305 streams from Monocypher):
//   C -> N  "EQC1" | mode | C static public | C ephemeral public | C nonce
//   N -> C  "EQN1" | N ephemeral public | N nonce | MAC_N
//   C -> N  MAC_C
// with K = BLAKE2b(key: pairing secret or pairing key, "equity-cluster/1" | H(transcript) | DH(eC, eN) | DH(eC, sN) |
// DH(sC, eN)): DH(eC, sN) needs the node's static secret and DH(sC, eN) the coordinator's, so each MAC proves the
// other side's identity, and the ephemeral exchange gives every session fresh keys.

#include "engine.h"
#include "expert_server.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace eqt::cluster {
using Key = std::array<uint8_t, 32>;

constexpr int default_port = 47823;

// A device's long-term X25519 key pair, kept in a file only this device reads.
struct Identity {
    Key secret{};
    Key public_key{};
    static Identity load_or_create(const std::string &path);
    std::string id() const; // short hex fingerprint of the public key
};

struct Endpoint {
    std::string host;
    int port = default_port;
    std::string kind; // "wifi", "usb", "lan" or "local"
};

// What a node's QR code holds: equity-node://pair?v=1&n=NAME&k=KEY&s=SECRET&e=HOST:PORT:KIND,...
struct PairingOffer {
    std::string name;
    Key node_key{};
    Key secret{};
    std::vector<Endpoint> endpoints;
    std::string uri() const;
    static PairingOffer parse(const std::string &uri);
};

// A paired peer as one side remembers it.
struct Peer {
    std::string name;
    Key key{};      // the peer's public key
    Key pair_key{}; // shared after pairing; authenticates later sessions
    std::vector<Endpoint> endpoints; // a node's addresses (coordinator side)
    Json to_json() const;
    static Peer from_json(const Json &json);
};

// The IPv4 addresses of this device's network interfaces, by kind; loopback excluded.
std::vector<Endpoint> local_endpoints(int port);

class Socket;

// The connection itself failed (closed, reset, unauthenticated frame), as opposed to an error the peer reported.
class LinkError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

// One authenticated, encrypted connection. Messages are a JSON header and an optional binary payload. Sends are
// serialized internally, so a cancellation can be sent while another thread waits for a reply; receives belong to
// one thread.
class Link {
  public:
    ~Link();
    Link(const Link &) = delete;
    Link &operator=(const Link &) = delete;

    struct Segment {
        const void *data;
        size_t bytes;
    };
    // One message: the header, then the segments as one binary payload.
    void send(const Json &header, std::initializer_list<Segment> payload = {});
    // The next message's header; its payload replaces `payload`'s contents (the buffer is reused). Throws when the
    // peer closed the link or a frame fails authentication.
    Json receive(std::vector<uint8_t> &payload);
    void close(); // unblocks a receive on another thread
    uint64_t bytes_sent() const { return bytes_sent_; }
    uint64_t bytes_received() const { return bytes_received_; }
    const std::string &peer_name() const { return peer_name_; }
    void set_peer_name(std::string name) { peer_name_ = std::move(name); }
    const Key &peer_key() const { return peer_key_; }
    std::string remote_address() const;

    // Coordinator: connects to `endpoint` and authenticates `node`. With `pairing_secret` (from the node's offer) a
    // first pairing; `pair_key` then receives the key for later sessions.
    static std::unique_ptr<Link> connect(const Endpoint &endpoint, const Identity &self, const Key &node_key,
                                         const Key *pairing_secret, const Key *pair_key_in, Key *pair_key_out,
                                         int timeout_ms);

  private:
    friend class NodeServer;
    Link();
    std::unique_ptr<Socket> socket_;
    struct Streams;
    std::unique_ptr<Streams> streams_;
    std::mutex send_mutex_;
    std::vector<uint8_t> send_buffer_; // guarded by send_mutex_
    std::string peer_name_;
    Key peer_key_{};
    std::atomic<uint64_t> bytes_sent_{0}, bytes_received_{0};
};

// A node: serves one coordinator at a time, with an engine loaded for the window it asks for.
class NodeServer {
  public:
    struct Model {
        std::string sha256;
        std::string path;
        std::string expert_pack; // empty without a pack
        uint64_t bytes = 0;
    };
    struct Config {
        std::string state_dir; // identity, paired coordinators, the KV file directory
        std::string name;
        int port = default_port;
        int threads = 4;
        std::vector<Model> models;
        Json device;                                // shown to coordinators: RAM, CPU, platform
        std::function<void(const Json &)> on_event; // pairing, sessions, loads (any thread)
        // The addresses the offer lists; empty: this device's interfaces (local_endpoints). The Android app passes
        // the networks it sees, since apps cannot always enumerate interfaces natively.
        std::vector<Endpoint> endpoints;
        std::vector<Endpoint> extra_endpoints; // listed first (an adb reverse tunnel to a USB-connected phone)
        // A window stays loaded this long after its coordinator disconnects, so a reconnection resumes it.
        int keep_loaded_seconds = 600;
        // A computer's GPU holds its windows' shared weights and KV cache (Engine option gpu_weights); memory then
        // holds the expert cache.
        bool gpu_weights = false;
    };
    explicit NodeServer(Config config);
    ~NodeServer();
    NodeServer(const NodeServer &) = delete;
    NodeServer &operator=(const NodeServer &) = delete;

    void start();
    void stop();
    // The current one-time offer; a successful pairing replaces its secret.
    PairingOffer offer();
    // The port start() got: the configured one, or the next free one.
    int port() const;
    // Addresses listed first in later offers (an adb reverse tunnel set up for the port start() got).
    void set_extra_endpoints(std::vector<Endpoint> endpoints);
    Json status() const;
    std::vector<Peer> paired() const;
    void forget(const std::string &peer_id);

  private:
    void accept_loop();
    void serve(std::unique_ptr<Socket> socket);
    void run_session(Link &link);
    std::shared_ptr<Engine> engine() const; // the reader thread cancels it while the session thread replaces it
    void release_engine();
    void janitor_loop();
    std::unique_ptr<Link> handshake(std::unique_ptr<Socket> socket, bool &paired_now);
    void save_peers() const;
    void emit(const Json &event) const;
    Json load_window(Link &link, const Json &request);
    Json load_experts(const Json &request);
    // One row's experts for the coordinator (expert parallelism), answered on the reader thread at once.
    void serve_experts(Link &link, const Json &header, const std::vector<uint8_t> &payload, std::vector<float> &out);

    Config config_;
    Identity identity_;
    mutable std::mutex mutex_; // guards everything below
    Key secret_{};
    std::vector<Peer> peers_;
    Json session_ = nullptr; // the active session, for status()
    std::unique_ptr<Socket> listener_;
    int listening_port_ = 0;
    std::thread accept_thread_, session_thread_, janitor_thread_;
    std::condition_variable janitor_wake_;
    std::atomic<bool> stopping_{false};
    std::atomic<bool> session_running_{false};
    Link *active_ = nullptr;
    mutable std::mutex engine_mutex_; // guards the four below; the engine serializes its own lifetime calls
    std::shared_ptr<Engine> engine_;
    Json loaded_ = nullptr;   // what engine_ holds: coordinator key, model, window and options
    std::chrono::steady_clock::time_point idle_since_{};
    bool idle_ = false;       // no session uses engine_
    int loaded_cache_mib_ = 0;
    std::shared_ptr<ExpertServer> experts_; // guarded by engine_mutex_
};

// The coordinator's remote stages.
class RemotePipeline : public Pipeline {
  public:
    struct Stage {
        Peer node;
        int begin = 0, end = 0;
        Json options; // context, batch and model tuning, as the coordinator loads them
    };
    // Connects to every stage (the lowest-latency endpoint of each) and starts their loads in parallel; wait()
    // returns when every node has loaded its window or throws the first failure.
    RemotePipeline(const Identity &self, std::string self_name, std::string model_sha256, std::vector<Stage> stages,
                   std::function<void(const Json &)> progress);
    ~RemotePipeline() override;
    void wait();

    bool begin(const Json &sampling, int reused) override;
    Output forward(int position, const llama_token_id *tokens, int count, const float *streams, size_t width,
                   bool decode, bool sample, bool hash_logits) override;
    void cancel() override;
    Json statistics() const override;
    Json finish() override;

  private:
    struct Remote;
    // Connects (again) to a remote's node and makes sure its window is loaded; true when it was already loaded.
    bool connect(Remote &remote, size_t index, const std::function<void(const Json &)> &progress);
    Identity self_;
    std::string model_sha256_;
    std::string self_name_;
    std::vector<std::unique_ptr<Remote>> remotes_;
    std::atomic<bool> cancelled_{false};
};

// Expert parallelism: the device that computes `expert` of `layer` for single decoded rows. shares[0] is the
// coordinator's fraction of every layer's experts, then each helper's in order; a fixed hash of (layer, expert)
// assigns them, so coordinator and helpers agree without exchanging lists.
int expert_owner(int layer, int expert, const std::vector<double> &shares);

// The coordinator's helpers for expert parallelism: while the coordinator computes its share of a decoded row's
// experts, each helper computes its own. One request (the row's input and the helper's experts with their routing
// weights) and one reply (their weighted sum) per MoE layer and helper, both a row of floats.
class ExpertPeers : public RemoteExperts {
  public:
    struct Helper {
        Peer node;
        double share = 0; // of every layer's experts
        Json options;     // the expert server's: cache cap, I/O
    };
    // Connects to every helper and loads its expert server in parallel; wait() returns when all are ready.
    ExpertPeers(const Identity &self, std::string self_name, std::string model_sha256, std::vector<Helper> helpers,
                double weights_scale, std::function<void(const Json &)> progress);
    ~ExpertPeers() override;
    void wait();

    bool remote(int layer, int expert) const override;
    void dispatch(int layer, const int32_t *selected, int count, const float *input, size_t width, const float *logits,
                  size_t n_expert) override;
    bool collect(int layer, float *out, size_t width) override;
    std::string error() const override { return error_; }
    void hint(int layer, const int *experts, size_t count) override;

    // Round trips of `bytes`-byte payloads each way, per helper: median and 90th percentile in milliseconds.
    Json measure_links(int count, size_t bytes);
    // Per helper: requests, experts, the coordinator's wait for replies and the helper's own statistics.
    Json statistics();

  private:
    struct Remote;
    Identity self_;
    std::string self_name_, model_sha256_;
    double weights_scale_ = 0;
    std::vector<double> shares_;
    std::vector<std::unique_ptr<Remote>> remotes_;
    std::vector<size_t> pending_; // helpers sent the current row
    std::vector<double> probabilities_;
    std::atomic<bool> failed_{false};
    std::string error_;
};

// First contact with a node from its offer: authenticates it, proves the secret and returns the paired node
// with the endpoint that answered first. Also returns the node's hello (device, models).
Peer pair(const Identity &self, const std::string &self_name, const PairingOffer &offer, Json *hello = nullptr);

// Connects to a paired node over its best endpoint (lowest measured round trip) and returns its hello, with the
// measured latency of every endpoint that answered.
Json probe(const Identity &self, const std::string &self_name, const Peer &node);
} // namespace eqt::cluster
