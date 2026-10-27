#include "cluster.h"

#include "monocypher.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#include <bcrypt.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace eqt::cluster {
namespace {
using Clock = std::chrono::steady_clock;
double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

constexpr const char *protocol = "equity-cluster/1";
// A prompt batch of 2,048 rows of Flash-Next's 10,240 stream floats is 80 MiB; larger frames are refused unread.
constexpr uint32_t max_frame_bytes = 96u << 20;
constexpr size_t client_hello_bytes = 4 + 1 + 32 + 32 + 16;
constexpr size_t node_hello_bytes = 4 + 32 + 16 + 32;
constexpr uint8_t mode_pair = 1, mode_session = 2;

void random_bytes(void *out, size_t size) {
#ifdef _WIN32
    if (BCryptGenRandom(nullptr, static_cast<PUCHAR>(out), static_cast<ULONG>(size), BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
        throw std::runtime_error("No system random source");
    }
#else
    auto *bytes = static_cast<uint8_t *>(out);
    while (size > 0) {
        const ssize_t got = getrandom(bytes, size, 0);
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error("No system random source");
        }
        bytes += got;
        size -= static_cast<size_t>(got);
    }
#endif
}

std::string hex(const uint8_t *data, size_t size) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string out(size * 2, '0');
    for (size_t i = 0; i < size; ++i) {
        out[2 * i] = digits[data[i] >> 4];
        out[2 * i + 1] = digits[data[i] & 15];
    }
    return out;
}

constexpr char b64_alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

std::string base64url(const uint8_t *data, size_t size) {
    std::string out;
    uint32_t buffer = 0;
    int bits = 0;
    for (size_t i = 0; i < size; ++i) {
        buffer = buffer << 8 | data[i];
        bits += 8;
        while (bits >= 6) {
            bits -= 6;
            out.push_back(b64_alphabet[buffer >> bits & 63]);
        }
    }
    if (bits > 0) {
        out.push_back(b64_alphabet[buffer << (6 - bits) & 63]);
    }
    return out;
}

Key key_from_base64url(const std::string &text) {
    Key key{};
    uint32_t buffer = 0;
    int bits = 0;
    size_t at = 0;
    for (const char c : text) {
        const char *found = std::strchr(b64_alphabet, c);
        if (!found || !c) {
            throw std::invalid_argument("Invalid key encoding");
        }
        buffer = buffer << 6 | static_cast<uint32_t>(found - b64_alphabet);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (at == key.size()) {
                throw std::invalid_argument("Key too long");
            }
            key[at++] = static_cast<uint8_t>(buffer >> bits & 255);
        }
    }
    if (at != key.size()) {
        throw std::invalid_argument("Key too short");
    }
    return key;
}

std::string url_encode(const std::string &text) {
    std::string out;
    for (const unsigned char c : text) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            static constexpr char digits[] = "0123456789ABCDEF";
            out.push_back('%');
            out.push_back(digits[c >> 4]);
            out.push_back(digits[c & 15]);
        }
    }
    return out;
}

std::string url_decode(const std::string &text) {
    std::string out;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '%' && i + 2 < text.size()) {
            out.push_back(static_cast<char>(std::stoi(text.substr(i + 1, 2), nullptr, 16)));
            i += 2;
        } else {
            out.push_back(text[i] == '+' ? ' ' : text[i]);
        }
    }
    return out;
}

bool all_zero(const Key &key) {
    uint8_t any = 0;
    for (const uint8_t b : key) {
        any |= b;
    }
    return any == 0;
}

// Keys of one session, from the handshake transcript and its three Diffie-Hellman results.
struct SessionKeys {
    Key mac{}, c2n{}, n2c{};
    uint8_t c2n_nonce[24]{}, n2c_nonce[24]{};
    ~SessionKeys() { crypto_wipe(this, sizeof(*this)); }
};

void derive(const Key &psk, const uint8_t *transcript, size_t transcript_bytes, const Key &dh1, const Key &dh2,
            const Key &dh3, SessionKeys &keys) {
    if (all_zero(dh1) || all_zero(dh2) || all_zero(dh3)) {
        throw std::runtime_error("Invalid key exchange");
    }
    uint8_t digest[64];
    crypto_blake2b(digest, sizeof(digest), transcript, transcript_bytes);
    std::vector<uint8_t> input;
    input.insert(input.end(), protocol, protocol + std::strlen(protocol));
    input.insert(input.end(), digest, digest + sizeof(digest));
    for (const Key *dh : {&dh1, &dh2, &dh3}) {
        input.insert(input.end(), dh->begin(), dh->end());
    }
    uint8_t master[64];
    crypto_blake2b_keyed(master, sizeof(master), psk.data(), psk.size(), input.data(), input.size());
    const auto expand = [&](const char *label, uint8_t *out, size_t size) {
        crypto_blake2b_keyed(out, size, master, sizeof(master), reinterpret_cast<const uint8_t *>(label), std::strlen(label));
    };
    expand("mac", keys.mac.data(), 32);
    expand("c2n", keys.c2n.data(), 32);
    expand("n2c", keys.n2c.data(), 32);
    expand("c2n nonce", keys.c2n_nonce, 24);
    expand("n2c nonce", keys.n2c_nonce, 24);
    crypto_wipe(master, sizeof(master));
    crypto_wipe(input.data(), input.size());
}

Key transcript_mac(const Key &mac_key, const char *role, const uint8_t *transcript, size_t bytes) {
    uint8_t digest[64];
    crypto_blake2b(digest, sizeof(digest), transcript, bytes);
    std::vector<uint8_t> input(role, role + std::strlen(role));
    input.insert(input.end(), digest, digest + sizeof(digest));
    Key mac{};
    crypto_blake2b_keyed(mac.data(), mac.size(), mac_key.data(), mac_key.size(), input.data(), input.size());
    return mac;
}

Key pairing_key(const Key &secret, const Key &coordinator, const Key &node) {
    std::vector<uint8_t> input;
    const std::string label = std::string(protocol) + " pair";
    input.insert(input.end(), label.begin(), label.end());
    input.insert(input.end(), coordinator.begin(), coordinator.end());
    input.insert(input.end(), node.begin(), node.end());
    Key key{};
    crypto_blake2b_keyed(key.data(), key.size(), secret.data(), secret.size(), input.data(), input.size());
    return key;
}

// Loopback, RFC 1918 private ranges, link-local and carrier-grade NAT (USB tethering and some routers use it).
bool private_address(const std::string &host) {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (std::sscanf(host.c_str(), "%u.%u.%u.%u", &a, &b, &c, &d) != 4) {
        return host == "::1" || host.rfind("fe80:", 0) == 0 || host.rfind("fd", 0) == 0 || host.rfind("fc", 0) == 0;
    }
    return a == 127 || a == 10 || (a == 172 && b >= 16 && b <= 31) || (a == 192 && b == 168) || (a == 169 && b == 254) ||
           (a == 100 && b >= 64 && b <= 127);
}

uint64_t available_memory() {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    return GlobalMemoryStatusEx(&status) ? status.ullAvailPhys : 0;
#else
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    uint64_t value = 0;
    std::string unit;
    while (meminfo >> key >> value >> unit) {
        if (key == "MemAvailable:") {
            return value * 1024;
        }
    }
    return 0;
#endif
}

uint64_t total_memory() {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    return GlobalMemoryStatusEx(&status) ? status.ullTotalPhys : 0;
#else
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    uint64_t value = 0;
    std::string unit;
    while (meminfo >> key >> value >> unit) {
        if (key == "MemTotal:") {
            return value * 1024;
        }
    }
    return 0;
#endif
}

#ifdef _WIN32
using Handle = SOCKET;
constexpr Handle no_socket = INVALID_SOCKET;
struct Winsock {
    Winsock() {
        WSADATA data;
        if (WSAStartup(MAKEWORD(2, 2), &data) != 0) {
            throw std::runtime_error("Winsock unavailable");
        }
    }
    ~Winsock() { WSACleanup(); }
};
void ensure_sockets() {
    static Winsock winsock;
}
int last_error() {
    return WSAGetLastError();
}
void close_handle(Handle handle) {
    closesocket(handle);
}
#else
using Handle = int;
constexpr Handle no_socket = -1;
void ensure_sockets() {}
void close_handle(Handle handle) {
    ::close(handle);
}
#endif
} // namespace

class Socket {
  public:
    explicit Socket(Handle handle) : handle_(handle) {}
    ~Socket() { close(); }
    Socket(const Socket &) = delete;
    Socket &operator=(const Socket &) = delete;

    static std::unique_ptr<Socket> connect(const std::string &host, int port, int timeout_ms) {
        ensure_sockets();
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo *found = nullptr;
        const std::string service = std::to_string(port);
        if (getaddrinfo(host.c_str(), service.c_str(), &hints, &found) != 0 || !found) {
            throw std::runtime_error("Cannot resolve " + host);
        }
        std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> addresses(found, freeaddrinfo);
        for (addrinfo *at = found; at; at = at->ai_next) {
            Handle handle = ::socket(at->ai_family, at->ai_socktype, at->ai_protocol);
            if (handle == no_socket) {
                continue;
            }
            auto socket = std::make_unique<Socket>(handle);
            if (socket->connect_with_timeout(at->ai_addr, static_cast<int>(at->ai_addrlen), timeout_ms)) {
                socket->configure();
                return socket;
            }
        }
        throw std::runtime_error("No answer from " + host + ":" + service);
    }

    static std::unique_ptr<Socket> listen(int port) {
        ensure_sockets();
        Handle handle = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (handle == no_socket) {
            throw std::runtime_error("Cannot open a listening socket");
        }
        auto socket = std::make_unique<Socket>(handle);
#ifndef _WIN32
        const int reuse = 1;
        setsockopt(handle, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#endif
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_ANY);
        address.sin_port = htons(static_cast<uint16_t>(port));
        if (::bind(handle, reinterpret_cast<sockaddr *>(&address), sizeof(address)) != 0 || ::listen(handle, 4) != 0) {
            throw std::runtime_error("Port " + std::to_string(port) + " is in use or not allowed");
        }
        return socket;
    }

    std::unique_ptr<Socket> accept() {
        sockaddr_storage address{};
        socklen_t size = sizeof(address);
        const Handle handle = ::accept(handle_, reinterpret_cast<sockaddr *>(&address), &size);
        if (handle == no_socket) {
            return nullptr;
        }
        auto socket = std::make_unique<Socket>(handle);
        socket->configure();
        return socket;
    }

    void send_all(const void *data, size_t size) {
        const auto *at = static_cast<const char *>(data);
        while (size > 0) {
#ifdef _WIN32
            const int sent = ::send(handle_, at, static_cast<int>(std::min<size_t>(size, 1 << 30)), 0);
#else
            // A peer that closed first must not raise SIGPIPE in this process.
            const ssize_t sent = ::send(handle_, at, size, MSG_NOSIGNAL);
#endif
            if (sent <= 0) {
                throw LinkError("Connection lost while sending");
            }
            at += sent;
            size -= static_cast<size_t>(sent);
        }
    }

    void receive_all(void *data, size_t size) {
        auto *at = static_cast<char *>(data);
        while (size > 0) {
#ifdef _WIN32
            const int got = ::recv(handle_, at, static_cast<int>(std::min<size_t>(size, 1 << 30)), 0);
#else
            const ssize_t got = ::recv(handle_, at, size, 0);
            if (got < 0 && errno == EINTR) {
                continue;
            }
#endif
            if (got <= 0) {
                throw LinkError(got == 0 ? "The other device closed the connection" : "Connection lost");
            }
            at += got;
            size -= static_cast<size_t>(got);
        }
    }

    // Bounds a blocking receive (the handshake); 0 removes the bound.
    void set_receive_timeout(int milliseconds) {
#ifdef _WIN32
        const DWORD value = static_cast<DWORD>(milliseconds);
        setsockopt(handle_, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&value), sizeof(value));
#else
        timeval value{milliseconds / 1000, (milliseconds % 1000) * 1000};
        setsockopt(handle_, SOL_SOCKET, SO_RCVTIMEO, &value, sizeof(value));
#endif
    }

    // Unblocks a receive or accept on another thread; the handle closes with the object.
    void shutdown() {
        const Handle handle = handle_.load();
        if (handle != no_socket) {
#ifdef _WIN32
            ::shutdown(handle, SD_BOTH);
#else
            ::shutdown(handle, SHUT_RDWR);
#endif
        }
    }

    void close() {
        const Handle handle = handle_.exchange(no_socket);
        if (handle != no_socket) {
            close_handle(handle);
        }
    }

    std::string peer() const {
        sockaddr_storage address{};
        socklen_t size = sizeof(address);
        if (getpeername(handle_, reinterpret_cast<sockaddr *>(&address), &size) != 0) {
            return {};
        }
        char host[INET6_ADDRSTRLEN] = {};
        if (address.ss_family == AF_INET) {
            inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in *>(&address)->sin_addr, host, sizeof(host));
        } else {
            inet_ntop(AF_INET6, &reinterpret_cast<sockaddr_in6 *>(&address)->sin6_addr, host, sizeof(host));
        }
        return host;
    }

  private:
    void configure() {
        // Each message goes out in one send; waiting to coalesce would only add latency to every token.
        const int on = 1;
        setsockopt(handle_, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char *>(&on), sizeof(on));
        setsockopt(handle_, SOL_SOCKET, SO_KEEPALIVE, reinterpret_cast<const char *>(&on), sizeof(on));
    }

    bool connect_with_timeout(const sockaddr *address, int size, int timeout_ms) {
#ifdef _WIN32
        u_long nonblocking = 1;
        ioctlsocket(handle_, FIONBIO, &nonblocking);
        if (::connect(handle_, address, size) != 0 && last_error() != WSAEWOULDBLOCK) {
            return false;
        }
        WSAPOLLFD poll_fd{handle_, POLLWRNORM, 0};
        if (WSAPoll(&poll_fd, 1, timeout_ms) != 1 || (poll_fd.revents & (POLLERR | POLLHUP))) {
            return false;
        }
        nonblocking = 0;
        ioctlsocket(handle_, FIONBIO, &nonblocking);
#else
        const int flags = fcntl(handle_, F_GETFL, 0);
        fcntl(handle_, F_SETFL, flags | O_NONBLOCK);
        if (::connect(handle_, address, static_cast<socklen_t>(size)) != 0 && errno != EINPROGRESS) {
            return false;
        }
        pollfd poll_fd{handle_, POLLOUT, 0};
        if (::poll(&poll_fd, 1, timeout_ms) != 1) {
            return false;
        }
        int error = 0;
        socklen_t length = sizeof(error);
        if (getsockopt(handle_, SOL_SOCKET, SO_ERROR, &error, &length) != 0 || error != 0) {
            return false;
        }
        fcntl(handle_, F_SETFL, flags);
#endif
        int error_value = 0;
        socklen_t error_size = sizeof(error_value);
        getsockopt(handle_, SOL_SOCKET, SO_ERROR, reinterpret_cast<char *>(&error_value), &error_size);
        return error_value == 0;
    }

    std::atomic<Handle> handle_;
};

Identity Identity::load_or_create(const std::string &path) {
    Identity identity;
    std::ifstream file(std::filesystem::path(path), std::ios::binary);
    if (file.read(reinterpret_cast<char *>(identity.secret.data()), identity.secret.size()) &&
        file.gcount() == static_cast<std::streamsize>(identity.secret.size())) {
        crypto_x25519_public_key(identity.public_key.data(), identity.secret.data());
        return identity;
    }
    file.close();
    random_bytes(identity.secret.data(), identity.secret.size());
    crypto_x25519_public_key(identity.public_key.data(), identity.secret.data());
    if (const auto parent = std::filesystem::path(path).parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    const std::string partial = path + ".partial";
    {
        std::ofstream out(std::filesystem::path(partial), std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(identity.secret.data()), identity.secret.size());
        if (!out.flush()) {
            throw std::runtime_error("Cannot store this device's cluster key");
        }
    }
#ifndef _WIN32
    chmod(partial.c_str(), 0600);
#endif
    std::filesystem::rename(std::filesystem::path(partial), std::filesystem::path(path));
    return identity;
}

std::string Identity::id() const {
    uint8_t digest[8];
    crypto_blake2b(digest, sizeof(digest), public_key.data(), public_key.size());
    return hex(digest, sizeof(digest));
}

std::string PairingOffer::uri() const {
    std::string endpoints_text;
    for (const auto &endpoint : endpoints) {
        endpoints_text += (endpoints_text.empty() ? "" : ",") + endpoint.host + ":" + std::to_string(endpoint.port) + ":" + endpoint.kind;
    }
    return "equity-node://pair?v=1&n=" + url_encode(name) + "&k=" + base64url(node_key.data(), node_key.size()) +
           "&s=" + base64url(secret.data(), secret.size()) + "&e=" + url_encode(endpoints_text);
}

PairingOffer PairingOffer::parse(const std::string &uri) {
    constexpr std::string_view prefix = "equity-node://pair?";
    if (uri.compare(0, prefix.size(), prefix) != 0) {
        throw std::invalid_argument("This is not an Equity node's pairing code");
    }
    PairingOffer offer;
    bool version = false, key = false, secret = false;
    size_t at = prefix.size();
    while (at < uri.size()) {
        const size_t end = std::min(uri.find('&', at), uri.size());
        const std::string pair = uri.substr(at, end - at);
        const size_t equals = pair.find('=');
        if (equals != std::string::npos) {
            const std::string name = pair.substr(0, equals), value = pair.substr(equals + 1);
            if (name == "v") {
                version = value == "1";
            } else if (name == "n") {
                offer.name = url_decode(value);
            } else if (name == "k") {
                offer.node_key = key_from_base64url(value);
                key = true;
            } else if (name == "s") {
                offer.secret = key_from_base64url(value);
                secret = true;
            } else if (name == "e") {
                const std::string list = url_decode(value);
                size_t from = 0;
                while (from < list.size()) {
                    const size_t comma = std::min(list.find(',', from), list.size());
                    const std::string item = list.substr(from, comma - from);
                    // host:port:kind; IPv6 hosts are not offered
                    const size_t first = item.find(':'), second = item.find(':', first + 1);
                    if (first != std::string::npos && second != std::string::npos) {
                        Endpoint endpoint{item.substr(0, first), std::stoi(item.substr(first + 1, second - first - 1)),
                                          item.substr(second + 1)};
                        if (endpoint.port > 0 && endpoint.port < 65536 && !endpoint.host.empty()) {
                            offer.endpoints.push_back(std::move(endpoint));
                        }
                    }
                    from = comma + 1;
                }
            }
        }
        at = end + 1;
    }
    if (!version || !key || !secret || offer.endpoints.empty()) {
        throw std::invalid_argument("The pairing code is incomplete or from another Equity version");
    }
    return offer;
}

Json Peer::to_json() const {
    Json list = Json::array();
    for (const auto &endpoint : endpoints) {
        list.push_back({{"host", endpoint.host}, {"port", endpoint.port}, {"kind", endpoint.kind}});
    }
    return {{"name", name}, {"key", base64url(key.data(), key.size())},
            {"pair_key", base64url(pair_key.data(), pair_key.size())}, {"endpoints", list}};
}

Peer Peer::from_json(const Json &json) {
    Peer peer;
    peer.name = json.value("name", std::string());
    peer.key = key_from_base64url(json.at("key").get<std::string>());
    peer.pair_key = key_from_base64url(json.at("pair_key").get<std::string>());
    for (const auto &endpoint : json.value("endpoints", Json::array())) {
        peer.endpoints.push_back({endpoint.at("host").get<std::string>(), endpoint.value("port", default_port),
                                  endpoint.value("kind", std::string("lan"))});
    }
    return peer;
}

std::vector<Endpoint> local_endpoints(int port) {
    std::vector<Endpoint> endpoints;
#ifdef _WIN32
    ensure_sockets();
    ULONG size = 16 * 1024;
    std::vector<uint8_t> buffer(size);
    auto *adapters = reinterpret_cast<IP_ADAPTER_ADDRESSES *>(buffer.data());
    if (GetAdaptersAddresses(AF_INET, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER, nullptr,
                             adapters, &size) == ERROR_BUFFER_OVERFLOW) {
        buffer.resize(size);
        adapters = reinterpret_cast<IP_ADAPTER_ADDRESSES *>(buffer.data());
        if (GetAdaptersAddresses(AF_INET, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER, nullptr,
                                 adapters, &size) != NO_ERROR) {
            return endpoints;
        }
    }
    for (auto *adapter = adapters; adapter; adapter = adapter->Next) {
        if (adapter->OperStatus != IfOperStatusUp || adapter->IfType == IF_TYPE_SOFTWARE_LOOPBACK) {
            continue;
        }
        std::wstring description = adapter->Description ? adapter->Description : L"";
        const std::wstring friendly = adapter->FriendlyName ? adapter->FriendlyName : L"";
        // Host-only and virtual switches (VirtualBox, Hyper-V and WSL, VMware, VPN taps, Bluetooth PAN) reach no
        // other device; offering them would only make a phone wait for their timeouts.
        bool virtual_adapter = false;
        for (const wchar_t *word : {L"Virtual", L"VMware", L"Hyper-V", L"vEthernet", L"TAP-", L"Bluetooth", L"WSL", L"Loopback"}) {
            virtual_adapter = virtual_adapter || description.find(word) != std::wstring::npos || friendly.find(word) != std::wstring::npos;
        }
        if (virtual_adapter) {
            continue;
        }
        const bool usb = description.find(L"NDIS") != std::wstring::npos || description.find(L"USB") != std::wstring::npos;
        const std::string kind = adapter->IfType == IF_TYPE_IEEE80211 ? "wifi" : usb ? "usb" : "lan";
        for (auto *address = adapter->FirstUnicastAddress; address; address = address->Next) {
            char host[INET_ADDRSTRLEN] = {};
            inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in *>(address->Address.lpSockaddr)->sin_addr, host, sizeof(host));
            if (std::strncmp(host, "169.254.", 8) != 0) {
                endpoints.push_back({host, port, kind});
            }
        }
    }
#else
    ifaddrs *list = nullptr;
    if (getifaddrs(&list) != 0) {
        return endpoints;
    }
    for (ifaddrs *at = list; at; at = at->ifa_next) {
        if (!at->ifa_addr || at->ifa_addr->sa_family != AF_INET || !(at->ifa_flags & IFF_UP) || (at->ifa_flags & IFF_LOOPBACK)) {
            continue;
        }
        const std::string name = at->ifa_name ? at->ifa_name : "";
        // Mobile data (rmnet, ccmni) and virtual bridges reach no paired device on the local network.
        bool skipped = false;
        for (const char *prefix : {"rmnet", "ccmni", "docker", "veth", "virbr", "br-", "tun", "dummy", "p2p"}) {
            skipped = skipped || name.rfind(prefix, 0) == 0;
        }
        if (skipped) {
            continue;
        }
        const std::string kind = name.rfind("wlan", 0) == 0 || name.rfind("wl", 0) == 0 || name.rfind("swlan", 0) == 0 ? "wifi"
                                 : name.rfind("rndis", 0) == 0 || name.rfind("usb", 0) == 0 || name.rfind("ncm", 0) == 0 ? "usb"
                                                                                                                         : "lan";
        char host[INET_ADDRSTRLEN] = {};
        inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in *>(at->ifa_addr)->sin_addr, host, sizeof(host));
        if (std::strncmp(host, "169.254.", 8) != 0) {
            endpoints.push_back({host, port, kind});
        }
    }
    freeifaddrs(list);
#endif
    // USB first: lower latency than Wi-Fi when both reach the same device.
    std::stable_sort(endpoints.begin(), endpoints.end(), [](const Endpoint &a, const Endpoint &b) {
        const auto rank = [](const std::string &kind) { return kind == "usb" ? 0 : kind == "lan" ? 1 : 2; };
        return rank(a.kind) < rank(b.kind);
    });
    return endpoints;
}

struct Link::Streams {
    crypto_aead_ctx send{}, receive{};
    ~Streams() { crypto_wipe(this, sizeof(*this)); }
};

Link::Link() : streams_(std::make_unique<Streams>()) {}
Link::~Link() {
    close();
}

void Link::close() {
    if (socket_) {
        socket_->shutdown();
    }
}

std::string Link::remote_address() const {
    return socket_ ? socket_->peer() : std::string();
}

void Link::send(const Json &header, std::initializer_list<Segment> payload) {
    const std::string text = header.dump();
    size_t bytes = 4 + text.size();
    for (const auto &segment : payload) {
        bytes += segment.bytes;
    }
    if (bytes > max_frame_bytes) {
        throw std::invalid_argument("Message exceeds the cluster frame limit");
    }
    std::lock_guard lock(send_mutex_);
    // [length][MAC][ciphertext of: header length, header, payload]; the length is authenticated as associated data.
    send_buffer_.resize(4 + 16 + bytes);
    uint8_t *frame = send_buffer_.data();
    const uint32_t length = static_cast<uint32_t>(bytes);
    std::memcpy(frame, &length, 4);
    uint8_t *plain = frame + 20;
    const uint32_t header_bytes = static_cast<uint32_t>(text.size());
    std::memcpy(plain, &header_bytes, 4);
    std::memcpy(plain + 4, text.data(), text.size());
    size_t at = 4 + text.size();
    for (const auto &segment : payload) {
        if (segment.bytes) {
            std::memcpy(plain + at, segment.data, segment.bytes);
        }
        at += segment.bytes;
    }
    crypto_aead_write(&streams_->send, plain, frame + 4, frame, 4, plain, bytes);
    socket_->send_all(frame, send_buffer_.size());
    bytes_sent_ += send_buffer_.size();
}

Json Link::receive(std::vector<uint8_t> &payload) {
    uint8_t prefix[20];
    socket_->receive_all(prefix, sizeof(prefix));
    uint32_t length = 0;
    std::memcpy(&length, prefix, 4);
    if (length < 4 || length > max_frame_bytes) {
        throw LinkError("Invalid cluster frame");
    }
    payload.resize(length);
    socket_->receive_all(payload.data(), length);
    if (crypto_aead_read(&streams_->receive, payload.data(), prefix + 4, prefix, 4, payload.data(), length) != 0) {
        throw LinkError("A cluster message failed authentication");
    }
    bytes_received_ += sizeof(prefix) + length;
    uint32_t header_bytes = 0;
    std::memcpy(&header_bytes, payload.data(), 4);
    if (header_bytes > length - 4) {
        throw std::runtime_error("Invalid cluster frame");
    }
    Json header = Json::parse(payload.begin() + 4, payload.begin() + 4 + header_bytes);
    payload.erase(payload.begin(), payload.begin() + 4 + header_bytes);
    return header;
}

std::unique_ptr<Link> Link::connect(const Endpoint &endpoint, const Identity &self, const Key &node_key,
                                    const Key *pairing_secret, const Key *pair_key_in, Key *pair_key_out, int timeout_ms) {
    if (!pairing_secret && !pair_key_in) {
        throw std::invalid_argument("A session needs a pairing secret or a pairing key");
    }
    auto link = std::unique_ptr<Link>(new Link());
    link->socket_ = Socket::connect(endpoint.host, endpoint.port, timeout_ms);
    link->socket_->set_receive_timeout(timeout_ms + 4000);
    Key ephemeral{}, ephemeral_public{};
    random_bytes(ephemeral.data(), ephemeral.size());
    crypto_x25519_public_key(ephemeral_public.data(), ephemeral.data());
    std::vector<uint8_t> transcript(client_hello_bytes);
    std::memcpy(transcript.data(), "EQC1", 4);
    transcript[4] = pairing_secret ? mode_pair : mode_session;
    std::memcpy(transcript.data() + 5, self.public_key.data(), 32);
    std::memcpy(transcript.data() + 37, ephemeral_public.data(), 32);
    random_bytes(transcript.data() + 69, 16);
    link->socket_->send_all(transcript.data(), transcript.size());

    uint8_t reply[node_hello_bytes];
    link->socket_->receive_all(reply, 4);
    if (std::memcmp(reply, "EQNR", 4) == 0) {
        uint8_t reason = 0;
        link->socket_->receive_all(&reason, 1);
        throw std::runtime_error(reason == 1 ? "The node does not know this device; pair it again with its QR code"
                                 : reason == 2 ? "The node is serving another device"
                                               : "The node refused the connection");
    }
    if (std::memcmp(reply, "EQN1", 4) != 0) {
        throw std::runtime_error("Not an Equity node");
    }
    link->socket_->receive_all(reply + 4, node_hello_bytes - 4);
    Key node_ephemeral{};
    std::memcpy(node_ephemeral.data(), reply + 4, 32);
    transcript.insert(transcript.end(), reply + 4, reply + 4 + 48);
    Key dh1{}, dh2{}, dh3{};
    crypto_x25519(dh1.data(), ephemeral.data(), node_ephemeral.data());
    crypto_x25519(dh2.data(), ephemeral.data(), node_key.data());
    crypto_x25519(dh3.data(), self.secret.data(), node_ephemeral.data());
    crypto_wipe(ephemeral.data(), ephemeral.size());
    SessionKeys keys;
    derive(pairing_secret ? *pairing_secret : *pair_key_in, transcript.data(), transcript.size(), dh1, dh2, dh3, keys);
    crypto_wipe(dh1.data(), 32);
    crypto_wipe(dh2.data(), 32);
    crypto_wipe(dh3.data(), 32);
    const Key node_mac = transcript_mac(keys.mac, "node", transcript.data(), transcript.size());
    if (crypto_verify32(node_mac.data(), reply + 52) != 0) {
        throw std::runtime_error(pairing_secret ? "This QR code is no longer valid, or belongs to another device"
                                                : "The node could not prove its identity");
    }
    const Key coordinator_mac = transcript_mac(keys.mac, "coordinator", transcript.data(), transcript.size());
    link->socket_->send_all(coordinator_mac.data(), coordinator_mac.size());
    crypto_aead_init_x(&link->streams_->send, keys.c2n.data(), keys.c2n_nonce);
    crypto_aead_init_x(&link->streams_->receive, keys.n2c.data(), keys.n2c_nonce);
    if (pairing_secret && pair_key_out) {
        *pair_key_out = pairing_key(*pairing_secret, self.public_key, node_key);
    }
    link->peer_key_ = node_key;
    link->socket_->set_receive_timeout(0);
    return link;
}

namespace {
// Engine options a coordinator may set on a node; paths, memory and threads are the node's own.
const char *const allowed_options[] = {
    "context", "batch", "io_threads", "direct_io", "prefetch", "coalesce_kib", "coalesce_gap",
    "prefill_prefetch_min_coverage", "speculative_pool", "lookahead_layers", "lookahead2_count", "read_priority",
    "prefetch_inflight", "expert_pack_split", "lookahead_router_q8", "lookahead_gate", "topk_in_graph",
    "prefetch_extra", "prefetch_count", "demand_io_threads", "bank_spin_us", "row_kernels", "poll", "gpu_expert_slots",
};
} // namespace

NodeServer::NodeServer(Config config) : config_(std::move(config)) {
    std::filesystem::create_directories(std::filesystem::path(config_.state_dir));
    identity_ = Identity::load_or_create((std::filesystem::path(config_.state_dir) / "identity.key").string());
    random_bytes(secret_.data(), secret_.size());
    std::ifstream file(std::filesystem::path(config_.state_dir) / "coordinators.json");
    if (file) {
        try {
            for (const auto &peer : Json::parse(file).value("coordinators", Json::array())) {
                peers_.push_back(Peer::from_json(peer));
            }
        } catch (const std::exception &) {
            peers_.clear(); // an unreadable list pairs again
        }
    }
}

NodeServer::~NodeServer() {
    stop();
}

void NodeServer::start() {
    if (accept_thread_.joinable()) {
        return;
    }
    stopping_ = false;
    // Another program may hold the port (an adb reverse tunnel listens on the phone's own port): the next free one
    // serves, and the offer names it.
    std::string failure;
    for (int port = config_.port; port < config_.port + 10 && !listener_; ++port) {
        try {
            listener_ = Socket::listen(port);
            listening_port_ = port;
        } catch (const std::exception &error) {
            failure = error.what();
        }
    }
    if (!listener_) {
        throw std::runtime_error(failure);
    }
    accept_thread_ = std::thread([this] { accept_loop(); });
    janitor_thread_ = std::thread([this] { janitor_loop(); });
    emit({{"event", "listening"}, {"port", listening_port_}});
}

void NodeServer::stop() {
    stopping_ = true;
    {
        std::lock_guard lock(mutex_);
        if (listener_) {
            listener_->shutdown();
            listener_->close();
        }
        if (active_) {
            active_->close();
        }
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    if (session_thread_.joinable()) {
        session_thread_.join();
    }
    janitor_wake_.notify_all();
    if (janitor_thread_.joinable()) {
        janitor_thread_.join();
    }
    release_engine();
    std::lock_guard lock(mutex_);
    listener_.reset();
}

void NodeServer::janitor_loop() {
    std::unique_lock lock(engine_mutex_);
    while (!stopping_) {
        janitor_wake_.wait_for(lock, std::chrono::seconds(5));
        if (engine_ && idle_ && Clock::now() - idle_since_ > std::chrono::seconds(config_.keep_loaded_seconds)) {
            auto released = std::move(engine_);
            loaded_ = nullptr;
            lock.unlock();
            released->unload();
            emit({{"event", "released"}, {"reason", "idle"}});
            lock.lock();
        }
    }
}

std::shared_ptr<Engine> NodeServer::engine() const {
    std::lock_guard lock(engine_mutex_);
    return engine_;
}

void NodeServer::release_engine() {
    std::shared_ptr<Engine> released;
    {
        std::lock_guard lock(engine_mutex_);
        released.swap(engine_);
        loaded_ = nullptr;
    }
    if (released) {
        released->unload();
    }
}

PairingOffer NodeServer::offer() {
    std::lock_guard lock(mutex_);
    PairingOffer offer;
    offer.name = config_.name;
    offer.node_key = identity_.public_key;
    offer.secret = secret_;
    offer.endpoints = config_.extra_endpoints;
    for (auto endpoint : config_.endpoints.empty() ? local_endpoints(listening_port_) : config_.endpoints) {
        endpoint.port = listening_port_;
        offer.endpoints.push_back(endpoint);
    }
    return offer;
}

int NodeServer::port() const {
    std::lock_guard lock(mutex_);
    return listening_port_;
}

void NodeServer::set_extra_endpoints(std::vector<Endpoint> endpoints) {
    std::lock_guard lock(mutex_);
    config_.extra_endpoints = std::move(endpoints);
}

Json NodeServer::status() const {
    std::lock_guard lock(mutex_);
    Json coordinators = Json::array();
    for (const auto &peer : peers_) {
        Identity view;
        view.public_key = peer.key;
        coordinators.push_back({{"id", view.id()}, {"name", peer.name}});
    }
    return {{"node_id", identity_.id()}, {"name", config_.name}, {"port", listening_port_},
            {"listening", static_cast<bool>(listener_)}, {"coordinators", coordinators}, {"session", session_}};
}

std::vector<Peer> NodeServer::paired() const {
    std::lock_guard lock(mutex_);
    return peers_;
}

void NodeServer::forget(const std::string &peer_id) {
    std::lock_guard lock(mutex_);
    std::erase_if(peers_, [&](const Peer &peer) {
        Identity view;
        view.public_key = peer.key;
        return view.id() == peer_id;
    });
    save_peers();
}

void NodeServer::save_peers() const {
    Json list = Json::array();
    for (const auto &peer : peers_) {
        list.push_back(peer.to_json());
    }
    const auto path = std::filesystem::path(config_.state_dir) / "coordinators.json";
    const auto partial = path.string() + ".partial";
    {
        std::ofstream out(std::filesystem::path(partial), std::ios::trunc);
        out << Json({{"coordinators", list}}).dump(2);
        if (!out.flush()) {
            return;
        }
    }
#ifndef _WIN32
    chmod(partial.c_str(), 0600);
#endif
    std::error_code ignored;
    std::filesystem::rename(std::filesystem::path(partial), path, ignored);
}

void NodeServer::emit(const Json &event) const {
    if (config_.on_event) {
        try {
            config_.on_event(event);
        } catch (...) {
        }
    }
}

void NodeServer::accept_loop() {
    while (!stopping_) {
        std::unique_ptr<Socket> socket;
        {
            Socket *listener = nullptr;
            {
                std::lock_guard lock(mutex_);
                listener = listener_.get();
            }
            if (!listener) {
                return;
            }
            socket = listener->accept();
        }
        if (!socket) {
            if (stopping_) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        // Only devices on a local network or cable: an address a mobile operator or the internet assigns is not one
        // of the owner's paired devices, whatever it would send.
        if (!private_address(socket->peer())) {
            emit({{"event", "refused"}, {"address", socket->peer()}, {"reason", "not a local address"}});
            continue;
        }
        // One coordinator at a time: a second one is told the node is busy, without a handshake.
        if (session_running_) {
            const uint8_t busy[5] = {'E', 'Q', 'N', 'R', 2};
            try {
                uint8_t hello[client_hello_bytes];
                socket->set_receive_timeout(2000);
                socket->receive_all(hello, sizeof(hello));
                socket->send_all(busy, sizeof(busy));
            } catch (...) {
            }
            continue;
        }
        if (session_thread_.joinable()) {
            session_thread_.join();
        }
        session_running_ = true;
        session_thread_ = std::thread([this, socket = std::move(socket)]() mutable {
            serve(std::move(socket));
            session_running_ = false;
        });
    }
}

std::unique_ptr<Link> NodeServer::handshake(std::unique_ptr<Socket> socket, bool &paired_now) {
    paired_now = false;
    socket->set_receive_timeout(6000);
    std::vector<uint8_t> transcript(client_hello_bytes);
    socket->receive_all(transcript.data(), transcript.size());
    if (std::memcmp(transcript.data(), "EQC1", 4) != 0 || (transcript[4] != mode_pair && transcript[4] != mode_session)) {
        return nullptr;
    }
    const bool pairing = transcript[4] == mode_pair;
    Key coordinator{}, coordinator_ephemeral{};
    std::memcpy(coordinator.data(), transcript.data() + 5, 32);
    std::memcpy(coordinator_ephemeral.data(), transcript.data() + 37, 32);
    Key psk{};
    std::string coordinator_name;
    {
        std::lock_guard lock(mutex_);
        if (pairing) {
            psk = secret_;
        } else {
            const auto known = std::find_if(peers_.begin(), peers_.end(), [&](const Peer &peer) { return peer.key == coordinator; });
            if (known == peers_.end()) {
                const uint8_t refused[5] = {'E', 'Q', 'N', 'R', 1};
                socket->send_all(refused, sizeof(refused));
                return nullptr;
            }
            psk = known->pair_key;
            coordinator_name = known->name;
        }
    }
    Key ephemeral{}, ephemeral_public{};
    random_bytes(ephemeral.data(), ephemeral.size());
    crypto_x25519_public_key(ephemeral_public.data(), ephemeral.data());
    uint8_t reply[node_hello_bytes];
    std::memcpy(reply, "EQN1", 4);
    std::memcpy(reply + 4, ephemeral_public.data(), 32);
    random_bytes(reply + 36, 16);
    transcript.insert(transcript.end(), reply + 4, reply + 4 + 48);
    Key dh1{}, dh2{}, dh3{};
    crypto_x25519(dh1.data(), ephemeral.data(), coordinator_ephemeral.data());
    crypto_x25519(dh2.data(), identity_.secret.data(), coordinator_ephemeral.data());
    crypto_x25519(dh3.data(), ephemeral.data(), coordinator.data());
    crypto_wipe(ephemeral.data(), ephemeral.size());
    SessionKeys keys;
    derive(psk, transcript.data(), transcript.size(), dh1, dh2, dh3, keys);
    crypto_wipe(dh1.data(), 32);
    crypto_wipe(dh2.data(), 32);
    crypto_wipe(dh3.data(), 32);
    const Key node_mac = transcript_mac(keys.mac, "node", transcript.data(), transcript.size());
    std::memcpy(reply + 52, node_mac.data(), 32);
    socket->send_all(reply, sizeof(reply));
    Key coordinator_mac{};
    socket->receive_all(coordinator_mac.data(), coordinator_mac.size());
    const Key expected = transcript_mac(keys.mac, "coordinator", transcript.data(), transcript.size());
    if (crypto_verify32(coordinator_mac.data(), expected.data()) != 0) {
        return nullptr;
    }
    auto link = std::unique_ptr<Link>(new Link());
    link->socket_ = std::move(socket);
    crypto_aead_init_x(&link->streams_->send, keys.n2c.data(), keys.n2c_nonce);
    crypto_aead_init_x(&link->streams_->receive, keys.c2n.data(), keys.c2n_nonce);
    link->peer_key_ = coordinator;
    link->peer_name_ = coordinator_name;
    if (pairing) {
        std::lock_guard lock(mutex_);
        Peer peer;
        peer.key = coordinator;
        peer.pair_key = pairing_key(secret_, coordinator, identity_.public_key);
        std::erase_if(peers_, [&](const Peer &known) { return known.key == coordinator; });
        peers_.push_back(peer);
        // The shown code is spent: the next pairing needs a new one.
        random_bytes(secret_.data(), secret_.size());
        save_peers();
        paired_now = true;
    }
    link->socket_->set_receive_timeout(0);
    return link;
}

void NodeServer::serve(std::unique_ptr<Socket> socket) {
    const std::string address = socket->peer();
    std::unique_ptr<Link> link;
    bool paired_now = false;
    try {
        link = handshake(std::move(socket), paired_now);
    } catch (const std::exception &) {
        link.reset();
    }
    if (!link) {
        emit({{"event", "refused"}, {"address", address}});
        return;
    }
    {
        std::lock_guard lock(mutex_);
        active_ = link.get();
    }
    try {
        run_session(*link);
    } catch (const std::exception &error) {
        emit({{"event", "error"}, {"message", error.what()}});
    }
    {
        std::lock_guard lock(mutex_);
        active_ = nullptr;
        session_ = nullptr;
    }
    // The window stays loaded for a while for this coordinator's reconnection; the janitor then gives the memory
    // back to the phone.
    {
        std::lock_guard lock(engine_mutex_);
        idle_ = true;
        idle_since_ = Clock::now();
    }
    emit({{"event", "disconnected"}, {"coordinator", link->peer_name()}});
}

Json NodeServer::load_experts(const Json &request) {
    const std::string sha = request.at("model_sha256").get<std::string>();
    const auto model = std::find_if(config_.models.begin(), config_.models.end(), [&](const Model &m) { return m.sha256 == sha; });
    if (model == config_.models.end()) {
        throw std::runtime_error(config_.name + " does not have this model");
    }
    release_engine();
    {
        std::lock_guard lock(engine_mutex_);
        experts_.reset();
    }
    const Json &given = request.value("options", Json::object());
    Json options = Json::object();
    for (const char *key : {"io_threads", "demand_io_threads", "direct_io", "coalesce_kib", "coalesce_gap", "expert_pack_split"}) {
        if (given.contains(key)) {
            options[key] = given.at(key);
        }
    }
    options["threads"] = config_.threads;
    options["gpu"] = config_.gpu_weights;
    if (!model->expert_pack.empty()) {
        options["expert_pack"] = model->expert_pack;
    }
    // Memory holds the expert cache, beside the server's own small buffers.
    const uint64_t mib = 1ull << 20, available = available_memory(), reserve = 512 * mib;
    const uint64_t wanted = static_cast<uint64_t>(given.value("max_cache_mib", 3072)) * mib;
    const uint64_t cache = std::min<uint64_t>(available > reserve ? available - reserve : 0, wanted);
    if (cache < std::min<uint64_t>(256 * mib, wanted)) {
        throw std::runtime_error(config_.name + " has " + std::to_string(available / mib) + " MiB free, too little for an expert cache");
    }
    options["expert_cache_mib"] = static_cast<int>(cache / mib);
    auto server = std::make_shared<ExpertServer>(model->path, options);
    Json info = server->info();
    info["expert_cache_mib"] = options["expert_cache_mib"];
    {
        std::lock_guard lock(engine_mutex_);
        experts_ = std::move(server);
    }
    emit({{"event", "experts_loaded"}, {"expert_cache_mib", info["expert_cache_mib"]}});
    return info;
}

void NodeServer::serve_experts(Link &link, const Json &header, const std::vector<uint8_t> &payload, std::vector<float> &out) {
    std::shared_ptr<ExpertServer> server;
    {
        std::lock_guard lock(engine_mutex_);
        server = experts_;
    }
    try {
        if (!server) {
            throw std::runtime_error("No expert server is loaded");
        }
        const auto start = Clock::now();
        const auto experts = header.at("experts").get<std::vector<int32_t>>();
        const auto weights = header.at("weights").get<std::vector<float>>();
        if (experts.empty() || experts.size() != weights.size() || payload.size() != server->width() * sizeof(float)) {
            throw std::invalid_argument("Malformed expert request");
        }
        out.resize(server->width());
        server->compute(header.at("layer").get<int>(), experts.data(), weights.data(), static_cast<int>(experts.size()),
                        reinterpret_cast<const float *>(payload.data()), out.data());
        link.send({{"type", "experts_out"}, {"layer", header.at("layer")}, {"seq", header.at("seq")}, {"ms", milliseconds(start)}},
                  {{out.data(), out.size() * sizeof(float)}});
        server->background();
    } catch (const std::exception &error) {
        link.send({{"type", "error"}, {"message", error.what()}, {"seq", header.value("seq", 0)}});
    }
}

Json NodeServer::load_window(Link &link, const Json &request) {
    const std::string sha = request.at("model_sha256").get<std::string>();
    const auto model = std::find_if(config_.models.begin(), config_.models.end(), [&](const Model &m) { return m.sha256 == sha; });
    if (model == config_.models.end()) {
        throw std::runtime_error(config_.name + " does not have this model");
    }
    const int begin = request.at("window").at("begin").get<int>(), end = request.at("window").at("end").get<int>();
    const Json footprint = window_footprint(model->path, begin, end);
    const Json &given = request.value("options", Json::object());
    Json options = Json::object();
    for (const char *key : allowed_options) {
        if (given.contains(key)) {
            options[key] = given.at(key);
        }
    }
    const int batch = options.value("batch", 512);
    const int context = options.value("context", 4096);
    // Memory: shared weights of the window, compute buffers, the KV state, the expert cache from what is left. A
    // prompt batch keeps its share of one layer's experts resident at once, so the cache never starts below it.
    const Json &hints = request.value("memory", Json::object());
    const uint64_t mib = 1ull << 20;
    const uint64_t shared = footprint.at("shared_bytes").get<uint64_t>();
    const uint64_t compute = static_cast<uint64_t>(hints.value("compute_mib_per_512", 540)) * mib * batch / 512;
    const bool kv_storage = request.value("kv_on_storage", false);
    // The same coordinator asking for the window this node still holds (a reconnection) gets it as it is, with
    // its state; anything else first gives the old window's memory back, then sizes the new one.
    Identity coordinator;
    coordinator.public_key = link.peer_key();
    const Json wanted = {{"coordinator", coordinator.id()}, {"model_sha256", sha}, {"begin", begin}, {"end", end},
                         {"context", context}, {"batch", batch}, {"kv_on_storage", kv_storage}};
    {
        std::lock_guard lock(engine_mutex_);
        if (engine_ && loaded_ == wanted) {
            idle_ = false;
            emit({{"event", "loaded"}, {"coordinator", link.peer_name()}, {"begin", begin}, {"end", end}, {"reused", true}});
            return {{"reused", true}, {"expert_cache_mib", loaded_cache_mib_}};
        }
    }
    release_engine();
    const uint64_t available = available_memory();
    const uint64_t kv = static_cast<uint64_t>(hints.value(kv_storage ? "kv_memory_mib_per_1k" : "context_mib_per_1k", 30)) *
                        mib * context / 1024 * (end - begin) / std::max(1, footprint.at("layers").get<int>()) + (kv_storage ? 128 * mib : 0);
    const uint64_t reserve = 384 * mib;
    const double experts = footprint.at("experts").get<double>(), used = footprint.at("experts_used").get<double>();
    const double share = experts > 0 ? 1 - std::pow(1 - used / experts, batch) : 1;
    const uint64_t working = static_cast<uint64_t>(footprint.at("largest_layer_routed_bytes").get<double>() * share);
    // gpu_weights: the shared weights are in GPU memory (the engine checks that they fit there); memory keeps the
    // lookahead's copies of the routers and mixers.
    const uint64_t fixed = (config_.gpu_weights ? footprint.at("lookahead_bytes").get<uint64_t>() : shared) + kv + compute + reserve;
    const uint64_t room = available > fixed ? available - fixed : 0;
    const uint64_t cache = std::min<uint64_t>(room, static_cast<uint64_t>(request.value("max_cache_mib", 3072)) * mib);
    if (cache < std::max<uint64_t>(working, 256 * mib)) {
        throw std::runtime_error(config_.name + " has " + std::to_string(available / mib) + " MiB free; layers " +
                                 std::to_string(begin) + "-" + std::to_string(end - 1) + " need about " +
                                 std::to_string((fixed + std::max<uint64_t>(working, 256 * mib)) / mib) + " MiB at batch " +
                                 std::to_string(batch));
    }
    options["layer_window"] = {{"begin", begin}, {"end", end}};
    options["threads"] = config_.threads;
    options["mmap"] = false;
    options["expert_streaming"] = true;
    options["gpu_weights"] = config_.gpu_weights;
    options["expert_cache_mib"] = static_cast<int>(cache / mib);
    options["memory_budget_mib"] = static_cast<int>(std::min<uint64_t>((fixed + cache) / mib + 1024, 16384));
    if (!model->expert_pack.empty()) {
        options["expert_pack"] = model->expert_pack;
    }
    if (kv_storage && !config_.gpu_weights) {
        const auto directory = std::filesystem::path(config_.state_dir) / "kv";
        std::filesystem::create_directories(directory);
        options["kv_file_dir"] = directory.string();
    }
    auto engine = std::make_shared<Engine>();
    engine->prepare();
    {
        std::lock_guard lock(engine_mutex_);
        engine_ = engine; // published first, so a cancellation reaches the load
        idle_ = false;
    }
    emit({{"event", "loading"}, {"coordinator", link.peer_name()}, {"begin", begin}, {"end", end}});
    int last = -1;
    Json info;
    try {
        info = engine->load(model->path, options, [&](const std::string &percent) {
            const int value = std::atoi(percent.c_str());
            if (value != last) {
                last = value;
                link.send({{"type", "progress"}, {"percent", value}});
            }
        });
    } catch (const std::exception &error) {
        // The O_DIRECT fallback the app applies to its own loads.
        if (std::string(error.what()).find("O_DIRECT") == std::string::npos || !options.value("direct_io", false)) {
            release_engine();
            throw;
        }
        options["direct_io"] = false;
        engine->prepare();
        info = engine->load(model->path, options);
    }
    {
        std::lock_guard lock(engine_mutex_);
        loaded_ = wanted;
        loaded_cache_mib_ = static_cast<int>(cache / mib);
    }
    emit({{"event", "loaded"}, {"coordinator", link.peer_name()}, {"begin", begin}, {"end", end},
          {"expert_cache_mib", cache / mib}});
    return {{"reused", false},
            {"expert_cache_mib", cache / mib},
            {"available_mib", available / mib},
            {"configuration", info}};
}

void NodeServer::run_session(Link &link) {
    // A reader thread takes cancellations and pings at once; everything else runs here, in order.
    std::mutex queue_mutex;
    std::condition_variable queue_ready;
    struct Request {
        Json header;
        std::vector<uint8_t> payload;
        Clock::time_point received;
    };
    std::deque<Request> queue;
    bool closed = false;
    std::thread reader([&] {
        std::vector<uint8_t> payload;
        std::vector<float> expert_out;
        try {
            while (true) {
                Json header = link.receive(payload);
                const std::string type = header.value("type", std::string());
                if (type == "cancel") {
                    if (const auto current = engine()) {
                        current->cancel();
                    }
                    continue;
                }
                if (type == "ping") {
                    // The payload comes back: round trips of a given size measure the link (ExpertPeers).
                    link.send({{"type", "pong"}, {"t", header.value("t", 0.0)}}, {{payload.data(), payload.size()}});
                    continue;
                }
                if (type == "experts") {
                    serve_experts(link, header, payload, expert_out);
                    continue;
                }
                if (type == "hint") {
                    std::shared_ptr<ExpertServer> server;
                    {
                        std::lock_guard lock(engine_mutex_);
                        server = experts_;
                    }
                    if (server) {
                        const auto experts = header.value("experts", std::vector<int32_t>());
                        server->hint(header.value("layer", -1), experts.data(), static_cast<int>(experts.size()));
                    }
                    continue;
                }
                std::lock_guard lock(queue_mutex);
                queue.push_back({std::move(header), payload, Clock::now()});
                queue_ready.notify_one();
            }
        } catch (const std::exception &) {
        }
        if (const auto current = engine()) {
            current->cancel();
        }
        std::lock_guard lock(queue_mutex);
        closed = true;
        queue_ready.notify_one();
    });
    struct Join {
        std::thread &thread;
        Link &link;
        ~Join() {
            link.close();
            thread.join();
        }
    } join{reader, link};

    std::vector<uint8_t> payload;
    std::vector<llama_token_id> tokens;
    while (true) {
        Json header;
        Clock::time_point received;
        {
            std::unique_lock lock(queue_mutex);
            queue_ready.wait(lock, [&] { return closed || !queue.empty(); });
            if (queue.empty()) {
                return;
            }
            header = std::move(queue.front().header);
            payload = std::move(queue.front().payload);
            received = queue.front().received;
            queue.pop_front();
        }
        const std::string type = header.value("type", std::string());
        try {
            if (type == "hello") {
                const std::string name = header.value("name", std::string("Coordinator"));
                {
                    std::lock_guard lock(mutex_);
                    for (auto &peer : peers_) {
                        if (peer.key == link.peer_key() && peer.name != name) {
                            peer.name = name;
                            save_peers();
                        }
                    }
                    session_ = {{"coordinator", name}, {"address", link.remote_address()}};
                }
                link.peer_name_ = name;
                Json models = Json::array();
                for (const auto &model : config_.models) {
                    models.push_back({{"sha256", model.sha256}, {"bytes", model.bytes}, {"pack", !model.expert_pack.empty()}});
                }
                Json device = config_.device;
                device["memory_total_bytes"] = total_memory();
                device["memory_available_bytes"] = available_memory();
                device["threads"] = config_.threads;
                device["gpu"] = config_.gpu_weights ? gpu_device() : Json(nullptr);
                link.send({{"type", "hello"}, {"name", config_.name}, {"node_id", identity_.id()}, {"device", device},
                           {"models", models}, {"engine", {{"revision", EQT_REV}, {"llama", EQT_LLAMA_STATE}}}});
                emit({{"event", "connected"}, {"coordinator", name}, {"address", link.remote_address()}});
            } else if (type == "load") {
                const Json loaded = load_window(link, header);
                link.send({{"type", "loaded"}, {"info", loaded}});
            } else if (type == "begin") {
                const auto current = engine();
                if (!current) {
                    throw std::runtime_error("No window is loaded");
                }
                current->prepare(); // a cancellation of the previous request no longer applies
                const bool ok = current->stage_begin(header.value("sampling", Json::object()), header.value("reused", 0));
                link.send({{"type", "begun"}, {"ok", ok}});
            } else if (type == "forward") {
                const auto current = engine();
                if (!current) {
                    throw std::runtime_error("No window is loaded");
                }
                const int count = header.at("count").get<int>();
                const size_t width = current->stage_width();
                const bool streams = header.value("streams", false);
                const size_t expected = static_cast<size_t>(count) * sizeof(llama_token_id) +
                                        (streams ? static_cast<size_t>(count) * width * sizeof(float) : 0);
                if (count <= 0 || payload.size() != expected) {
                    throw std::invalid_argument("Forward payload size differs from its header");
                }
                tokens.resize(count);
                std::memcpy(tokens.data(), payload.data(), static_cast<size_t>(count) * sizeof(llama_token_id));
                Engine::StageStep step;
                step.position = header.at("position").get<int>();
                step.tokens = tokens.data();
                step.count = count;
                // the float rows follow the token IDs; the frame keeps them 4-byte aligned
                step.streams = streams ? reinterpret_cast<const float *>(payload.data() + count * sizeof(llama_token_id)) : nullptr;
                step.decode = header.value("decode", false);
                step.sample = header.value("sample", false);
                step.hash_logits = header.value("hash_logits", false);
                const double queued_ms = milliseconds(received);
                const auto stage_start = Clock::now();
                const auto result = current->stage_forward(step);
                const double stage_ms = milliseconds(stage_start);
                // node_ms: from the request's arrival to its answer, so the coordinator can tell the link apart
                Json reply = {{"type", "forwarded"}, {"compute_ms", result.compute_ms}, {"node_ms", milliseconds(received)},
                              {"queued_ms", queued_ms}, {"stage_ms", stage_ms}};
                if (result.streams) {
                    link.send(reply, {{result.streams, static_cast<size_t>(count) * width * sizeof(float)}});
                } else {
                    reply["token"] = result.token;
                    if (!result.logits_sha256.empty()) {
                        reply["logits_sha256"] = result.logits_sha256;
                    }
                    link.send(reply);
                }
            } else if (type == "experts_load") {
                link.send({{"type", "experts_loaded"}, {"info", load_experts(header)}});
            } else if (type == "experts_stats") {
                std::shared_ptr<ExpertServer> server;
                {
                    std::lock_guard lock(engine_mutex_);
                    server = experts_;
                }
                link.send({{"type", "experts_stats"}, {"statistics", server ? server->statistics() : Json(nullptr)}});
            } else if (type == "stats") {
                const auto current = engine();
                link.send({{"type", "stats"}, {"statistics", current ? current->stage_statistics() : Json(nullptr)}});
            } else if (type == "unload") {
                release_engine();
                link.send({{"type", "unloaded"}});
            } else {
                throw std::invalid_argument("Unknown request: " + type);
            }
        } catch (const std::exception &error) {
            const bool cancelled = std::string(error.what()) == "Stage cancelled" ||
                                   std::string(error.what()) == "Loading cancelled";
            link.send({{"type", "error"}, {"message", error.what()}, {"cancelled", cancelled}});
        }
    }
}

namespace {
// The answer to a request, skipping pongs of probes sent before it.
Json reply(Link &link, std::vector<uint8_t> &payload, const char *expected) {
    while (true) {
        Json header = link.receive(payload);
        const std::string type = header.value("type", std::string());
        if (type == expected) {
            return header;
        }
        if (type == "error") {
            if (header.value("cancelled", false)) {
                return header;
            }
            throw std::runtime_error(link.peer_name() + ": " + header.value("message", std::string("request failed")));
        }
        if (type != "pong" && type != "progress") {
            throw std::runtime_error(link.peer_name() + ": unexpected reply " + type);
        }
    }
}

struct Connected {
    std::unique_ptr<Link> link;
    Endpoint endpoint;
    double rtt_ms = 0;
    Json hello;
};

double ping(Link &link, std::vector<uint8_t> &payload) {
    std::vector<double> samples;
    for (int i = 0; i < 3; ++i) {
        const auto start = Clock::now();
        link.send({{"type", "ping"}, {"t", static_cast<double>(i)}});
        reply(link, payload, "pong");
        samples.push_back(milliseconds(start));
    }
    std::sort(samples.begin(), samples.end());
    return samples[1];
}

// Tries a paired node's endpoints one after another (a node serves one connection at a time) and keeps the one
// with the lowest round trip; `report` receives every endpoint's outcome.
Connected connect_best(const Identity &self, const std::string &self_name, const Peer &node, Json *report) {
    Connected best;
    std::string failure = "No address of " + node.name + " answered";
    for (const auto &endpoint : node.endpoints) {
        Json entry = {{"host", endpoint.host}, {"port", endpoint.port}, {"kind", endpoint.kind}};
        try {
            auto link = Link::connect(endpoint, self, node.key, nullptr, &node.pair_key, nullptr, 1500);
            link->set_peer_name(node.name);
            std::vector<uint8_t> payload;
            link->send({{"type", "hello"}, {"name", self_name}});
            Json hello = reply(*link, payload, "hello");
            const double rtt = ping(*link, payload);
            entry["rtt_ms"] = rtt;
            if (!best.link || rtt < best.rtt_ms) {
                best = {std::move(link), endpoint, rtt, std::move(hello)};
            }
        } catch (const std::exception &error) {
            entry["error"] = error.what();
            failure = node.name + ": " + error.what();
        }
        if (report) {
            report->push_back(entry);
        }
    }
    if (!best.link) {
        throw std::runtime_error(failure);
    }
    return best;
}
} // namespace

Peer pair(const Identity &self, const std::string &self_name, const PairingOffer &offer, Json *hello) {
    std::string failure = "No address of " + offer.name + " answered";
    for (const auto &endpoint : offer.endpoints) {
        try {
            Key pair_key{};
            auto link = Link::connect(endpoint, self, offer.node_key, &offer.secret, nullptr, &pair_key, 2500);
            link->set_peer_name(offer.name);
            std::vector<uint8_t> payload;
            link->send({{"type", "hello"}, {"name", self_name}});
            Json answer = reply(*link, payload, "hello");
            Peer peer;
            peer.name = answer.value("name", offer.name);
            peer.key = offer.node_key;
            peer.pair_key = pair_key;
            // The endpoint that answered first, then the others the node offered.
            peer.endpoints.push_back(endpoint);
            for (const auto &other : offer.endpoints) {
                if (other.host != endpoint.host || other.port != endpoint.port) {
                    peer.endpoints.push_back(other);
                }
            }
            if (hello) {
                *hello = answer;
            }
            return peer;
        } catch (const std::exception &error) {
            failure = offer.name + ": " + error.what();
            // A node that verified this secret has spent it: further endpoints would be refused.
            if (std::string(error.what()).find("QR code") != std::string::npos) {
                break;
            }
        }
    }
    throw std::runtime_error(failure);
}

Json probe(const Identity &self, const std::string &self_name, const Peer &node) {
    Json report = Json::array();
    try {
        auto best = connect_best(self, self_name, node, &report);
        return {{"reachable", true}, {"hello", best.hello}, {"endpoint", {{"host", best.endpoint.host}, {"kind", best.endpoint.kind}}},
                {"rtt_ms", best.rtt_ms}, {"endpoints", report}};
    } catch (const std::exception &error) {
        return {{"reachable", false}, {"error", error.what()}, {"endpoints", report}};
    }
}

struct RemotePipeline::Remote {
    Stage stage;
    Connected connected;
    std::mutex link_mutex; // a cancellation from another thread may meet a reconnection replacing the link
    std::thread loader;
    std::exception_ptr failure;
    Json loaded;
    int reconnections = 0;
    std::vector<uint8_t> payload; // the last reply's payload: the next stage's input streams
    // Per-request phases: prompt (prefill) and answer (decode) batches.
    struct Phase {
        uint64_t batches = 0, tokens = 0;
        double compute_ms = 0, node_ms = 0, queued_ms = 0, stage_ms = 0, round_trip_ms = 0;
    } prompt, answer;
};

bool RemotePipeline::connect(Remote &remote, size_t index, const std::function<void(const Json &)> &progress) {
    Json endpoints = Json::array();
    Connected connected = connect_best(self_, self_name_, remote.stage.node, &endpoints);
    {
        std::lock_guard lock(remote.link_mutex);
        remote.connected = std::move(connected);
    }
    if (progress) {
        progress({{"stage", index}, {"event", "connected"}, {"node", remote.stage.node.name},
                  {"endpoint", {{"host", remote.connected.endpoint.host}, {"kind", remote.connected.endpoint.kind}}},
                  {"rtt_ms", remote.connected.rtt_ms}, {"endpoints", endpoints}});
    }
    Link &link = *remote.connected.link;
    link.send({{"type", "load"},
               {"model_sha256", model_sha256_},
               {"window", {{"begin", remote.stage.begin}, {"end", remote.stage.end}}},
               {"options", remote.stage.options},
               {"memory", remote.stage.options.value("memory", Json::object())},
               {"kv_on_storage", remote.stage.options.value("kv_on_storage", false)},
               {"max_cache_mib", remote.stage.options.value("max_cache_mib", 3072)}});
    while (true) {
        Json header = link.receive(remote.payload);
        const std::string type = header.value("type", std::string());
        if (type == "progress") {
            if (progress) {
                progress({{"stage", index}, {"event", "progress"}, {"node", remote.stage.node.name},
                          {"percent", header.value("percent", 0)}});
            }
            continue;
        }
        if (type == "loaded") {
            remote.loaded = header.value("info", Json::object());
            return remote.loaded.value("reused", false);
        }
        if (type == "error") {
            throw std::runtime_error(remote.stage.node.name + ": " + header.value("message", std::string("load failed")));
        }
    }
}

RemotePipeline::RemotePipeline(const Identity &self, std::string self_name, std::string model_sha256,
                               std::vector<Stage> stages, std::function<void(const Json &)> progress)
    : self_(self), model_sha256_(std::move(model_sha256)), self_name_(std::move(self_name)) {
    if (stages.empty()) {
        throw std::invalid_argument("A cluster needs at least one remote stage");
    }
    for (auto &stage : stages) {
        auto remote = std::make_unique<Remote>();
        remote->stage = std::move(stage);
        remotes_.push_back(std::move(remote));
    }
    // Connect and load every node in parallel; each reports its own progress.
    for (size_t i = 0; i < remotes_.size(); ++i) {
        Remote &remote = *remotes_[i];
        remote.loader = std::thread([this, &remote, progress, i] {
            try {
                connect(remote, i, progress);
            } catch (...) {
                remote.failure = std::current_exception();
            }
        });
    }
}

RemotePipeline::~RemotePipeline() {
    cancel();
    for (auto &remote : remotes_) {
        {
            std::lock_guard lock(remote->link_mutex);
            if (remote->connected.link) {
                remote->connected.link->close();
            }
        }
        if (remote->loader.joinable()) {
            remote->loader.join();
        }
    }
}

void RemotePipeline::wait() {
    for (auto &remote : remotes_) {
        if (remote->loader.joinable()) {
            remote->loader.join();
        }
    }
    for (auto &remote : remotes_) {
        if (remote->failure) {
            std::rethrow_exception(remote->failure);
        }
    }
}

bool RemotePipeline::begin(const Json &sampling, int reused) {
    cancelled_ = false;
    bool all = true;
    for (size_t i = 0; i < remotes_.size(); ++i) {
        Remote &remote = *remotes_[i];
        remote.prompt = {};
        remote.answer = {};
        // A link that dropped while idle (the phone slept, Wi-Fi roamed) is reconnected once; a node that kept its
        // window answers with its state, otherwise every stage rebuilds the prefix.
        for (int attempt = 0;; ++attempt) {
            try {
                Link &link = *remote.connected.link;
                link.send({{"type", "begin"}, {"sampling", sampling}, {"reused", reused}});
                const Json answer = reply(link, remote.payload, "begun");
                all = answer.value("ok", false) && all;
                break;
            } catch (const LinkError &) {
                if (attempt > 0 || cancelled_) {
                    throw;
                }
                ++remote.reconnections;
                connect(remote, i, nullptr);
            }
        }
    }
    return all;
}

Pipeline::Output RemotePipeline::forward(int position, const llama_token_id *tokens, int count, const float *streams,
                                         size_t width, bool decode, bool sample, bool hash_logits) {
    Output output;
    const float *current = streams;
    for (size_t i = 0; i < remotes_.size(); ++i) {
        Remote &remote = *remotes_[i];
        const bool last = i + 1 == remotes_.size();
        const auto start = Clock::now();
        Json answer;
        for (int attempt = 0;; ++attempt) {
            try {
                Link &link = *remote.connected.link;
                link.send({{"type", "forward"}, {"position", position}, {"count", count}, {"streams", current != nullptr},
                           {"decode", decode}, {"sample", last && sample}, {"hash_logits", last && hash_logits}},
                          {{tokens, static_cast<size_t>(count) * sizeof(llama_token_id)},
                           {current, current ? static_cast<size_t>(count) * width * sizeof(float) : 0}});
                answer = reply(link, remote.payload, "forwarded");
                break;
            } catch (const LinkError &) {
                // Resumes only where the node's kept state ends exactly at this batch; otherwise its answer is
                // an error and the request fails, to be rebuilt by the next one.
                if (attempt > 0 || cancelled_) {
                    throw;
                }
                ++remote.reconnections;
                connect(remote, i, nullptr);
            }
        }
        if (answer.value("type", std::string()) == "error") {
            return {}; // cancelled: the coordinator ends the request
        }
        auto &phase = decode ? remote.answer : remote.prompt;
        ++phase.batches;
        phase.tokens += static_cast<uint64_t>(count);
        phase.compute_ms += answer.value("compute_ms", 0.0);
        phase.node_ms += answer.value("node_ms", 0.0);
        phase.queued_ms += answer.value("queued_ms", 0.0);
        phase.stage_ms += answer.value("stage_ms", 0.0);
        phase.round_trip_ms += milliseconds(start);
        if (last) {
            output.token = answer.value("token", -1);
            output.logits_sha256 = answer.value("logits_sha256", std::string());
        } else {
            if (remote.payload.size() != static_cast<size_t>(count) * width * sizeof(float)) {
                throw std::runtime_error(remote.stage.node.name + " returned streams of the wrong size");
            }
            current = reinterpret_cast<const float *>(remote.payload.data());
        }
        if (cancelled_) {
            return {};
        }
    }
    return output;
}

Json RemotePipeline::finish() {
    Json nodes = Json::array();
    for (auto &remote : remotes_) {
        try {
            Link &link = *remote->connected.link;
            link.send({{"type", "stats"}});
            nodes.push_back({{"node", remote->stage.node.name}, {"statistics", reply(link, remote->payload, "stats").value("statistics", Json(nullptr))}});
        } catch (const std::exception &error) {
            nodes.push_back({{"node", remote->stage.node.name}, {"error", error.what()}});
        }
    }
    return nodes;
}

void RemotePipeline::cancel() {
    cancelled_ = true;
    for (auto &remote : remotes_) {
        std::lock_guard lock(remote->link_mutex);
        if (remote->connected.link) {
            try {
                remote->connected.link->send({{"type", "cancel"}});
            } catch (...) {
            }
        }
    }
}

Json RemotePipeline::statistics() const {
    Json stages = Json::array();
    for (const auto &remote : remotes_) {
        const auto phase = [](const Remote::Phase &p) {
            return Json{{"batches", p.batches},
                        {"tokens", p.tokens},
                        {"compute_ms", p.compute_ms},
                        {"node_ms", p.node_ms},
                        {"queued_ms", p.queued_ms},
                        {"stage_ms", p.stage_ms},
                        {"round_trip_ms", p.round_trip_ms},
                        // Per batch: the node's time outside its evaluation, and the link (the round trip less the
                        // node's time from arrival to answer).
                        {"node_overhead_ms_per_batch", p.batches ? Json((p.node_ms - p.compute_ms) / p.batches) : Json(nullptr)},
                        {"link_ms_per_batch", p.batches ? Json((p.round_trip_ms - p.node_ms) / p.batches) : Json(nullptr)}};
        };
        const auto *link = remote->connected.link.get();
        stages.push_back({{"node", remote->stage.node.name},
                          {"begin", remote->stage.begin},
                          {"end", remote->stage.end},
                          {"endpoint", {{"host", remote->connected.endpoint.host}, {"kind", remote->connected.endpoint.kind}}},
                          {"connect_rtt_ms", remote->connected.rtt_ms},
                          {"expert_cache_mib", remote->loaded.value("expert_cache_mib", Json(nullptr))},
                          {"reconnections", remote->reconnections},
                          {"prompt", phase(remote->prompt)},
                          {"answer", phase(remote->answer)},
                          {"bytes_sent", link ? Json(link->bytes_sent()) : Json(nullptr)},
                          {"bytes_received", link ? Json(link->bytes_received()) : Json(nullptr)}});
    }
    return stages;
}
int expert_owner(int layer, int expert, const std::vector<double> &shares) {
    // SplitMix64 of (layer, expert) to a uniform fraction, then the share it falls in.
    uint64_t z = (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32 | static_cast<uint32_t>(expert)) + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = static_cast<double>(z >> 11) * 0x1.0p-53;
    double edge = 0;
    for (size_t i = 0; i < shares.size(); ++i) {
        edge += shares[i];
        if (u < edge) {
            return static_cast<int>(i);
        }
    }
    return 0;
}

struct ExpertPeers::Remote {
    Helper helper;
    Connected connected;
    std::thread loader;
    std::exception_ptr failure;
    Json loaded;
    std::vector<uint8_t> payload;
    uint64_t sequence = 0; // of the last request
    uint64_t requests = 0, experts = 0, hints = 0;
    double wait_ms = 0, server_ms = 0;
    std::vector<int32_t> ids;
    std::vector<float> weights;
};

ExpertPeers::ExpertPeers(const Identity &self, std::string self_name, std::string model_sha256, std::vector<Helper> helpers,
                         double weights_scale, std::function<void(const Json &)> progress)
    : self_(self), self_name_(std::move(self_name)), model_sha256_(std::move(model_sha256)), weights_scale_(weights_scale) {
    if (helpers.empty()) {
        throw std::invalid_argument("Expert parallelism needs at least one helper");
    }
    double helped = 0;
    for (const auto &helper : helpers) {
        if (!(helper.share > 0) || helper.share >= 1) {
            throw std::invalid_argument("A helper's share of the experts must be in (0, 1)");
        }
        helped += helper.share;
    }
    if (helped >= 1) {
        throw std::invalid_argument("The helpers' shares must leave the coordinator some experts");
    }
    shares_.push_back(1 - helped);
    for (auto &helper : helpers) {
        shares_.push_back(helper.share);
        auto remote = std::make_unique<Remote>();
        remote->helper = std::move(helper);
        remotes_.push_back(std::move(remote));
    }
    for (size_t i = 0; i < remotes_.size(); ++i) {
        Remote &remote = *remotes_[i];
        remote.loader = std::thread([this, &remote, progress, i] {
            try {
                remote.connected = connect_best(self_, self_name_, remote.helper.node, nullptr);
                if (progress) {
                    progress({{"helper", i}, {"event", "connected"}, {"node", remote.helper.node.name},
                              {"endpoint", {{"host", remote.connected.endpoint.host}, {"kind", remote.connected.endpoint.kind}}},
                              {"rtt_ms", remote.connected.rtt_ms}});
                }
                Link &link = *remote.connected.link;
                link.send({{"type", "experts_load"}, {"model_sha256", model_sha256_}, {"options", remote.helper.options}});
                remote.loaded = reply(link, remote.payload, "experts_loaded").value("info", Json::object());
                if (progress) {
                    progress({{"helper", i}, {"event", "loaded"}, {"node", remote.helper.node.name}, {"info", remote.loaded}});
                }
            } catch (...) {
                remote.failure = std::current_exception();
            }
        });
    }
}

ExpertPeers::~ExpertPeers() {
    for (auto &remote : remotes_) {
        if (remote->connected.link) {
            remote->connected.link->close();
        }
        if (remote->loader.joinable()) {
            remote->loader.join();
        }
    }
}

void ExpertPeers::wait() {
    for (auto &remote : remotes_) {
        if (remote->loader.joinable()) {
            remote->loader.join();
        }
    }
    for (auto &remote : remotes_) {
        if (remote->failure) {
            std::rethrow_exception(remote->failure);
        }
    }
}

bool ExpertPeers::remote(int layer, int expert) const {
    return expert_owner(layer, expert, shares_) != 0;
}

void ExpertPeers::dispatch(int layer, const int32_t *selected, int count, const float *input, size_t width,
                           const float *logits, size_t n_expert) {
    pending_.clear();
    if (failed_) {
        return;
    }
    // The graph's routing weights (build_moe_ffn, qwen4exp): softmax over every logit, normalized over the
    // selection with the sum clamped at F16's smallest normal, then scaled.
    const double top = *std::max_element(logits, logits + n_expert);
    double total = 0;
    for (size_t i = 0; i < n_expert; ++i) {
        total += std::exp(static_cast<double>(logits[i]) - top);
    }
    probabilities_.resize(static_cast<size_t>(count));
    double chosen = 0;
    for (int i = 0; i < count; ++i) {
        probabilities_[i] = std::exp(static_cast<double>(logits[selected[i]]) - top) / total;
        chosen += probabilities_[i];
    }
    chosen = std::max(chosen, 6.103515625e-5);
    const double scale = weights_scale_ != 0 && weights_scale_ != 1 ? weights_scale_ : 1;
    try {
        for (size_t h = 0; h < remotes_.size(); ++h) {
            Remote &remote = *remotes_[h];
            remote.ids.clear();
            remote.weights.clear();
            for (int i = 0; i < count; ++i) {
                if (expert_owner(layer, selected[i], shares_) == static_cast<int>(h) + 1) {
                    remote.ids.push_back(selected[i]);
                    remote.weights.push_back(static_cast<float>(probabilities_[i] / chosen * scale));
                }
            }
            if (remote.ids.empty()) {
                continue;
            }
            remote.connected.link->send({{"type", "experts"}, {"layer", layer}, {"seq", ++remote.sequence},
                                         {"experts", remote.ids}, {"weights", remote.weights}},
                                        {{input, width * sizeof(float)}});
            ++remote.requests;
            remote.experts += remote.ids.size();
            pending_.push_back(h);
        }
    } catch (const std::exception &failure) {
        error_ = failure.what();
        failed_ = true;
    }
}

bool ExpertPeers::collect(int layer, float *out, size_t width) {
    if (failed_) {
        return false;
    }
    try {
        for (const size_t h : pending_) {
            Remote &remote = *remotes_[h];
            const auto start = Clock::now();
            Json header;
            while (true) {
                header = remote.connected.link->receive(remote.payload);
                const std::string type = header.value("type", std::string());
                const uint64_t sequence = header.value("seq", uint64_t{0});
                if (type == "error" && sequence == remote.sequence) {
                    throw std::runtime_error(remote.helper.node.name + ": " + header.value("message", std::string("failed")));
                }
                // Replies to rows of an interrupted request, and pongs, are skipped.
                if (type == "experts_out" && sequence == remote.sequence) {
                    break;
                }
            }
            remote.wait_ms += milliseconds(start);
            remote.server_ms += header.value("ms", 0.0);
            if (header.value("layer", -1) != layer || remote.payload.size() != width * sizeof(float)) {
                throw std::runtime_error(remote.helper.node.name + ": a reply for another row");
            }
            const auto *sum = reinterpret_cast<const float *>(remote.payload.data());
            for (size_t i = 0; i < width; ++i) {
                out[i] += sum[i];
            }
        }
        pending_.clear();
        return true;
    } catch (const std::exception &failure) {
        error_ = failure.what();
        failed_ = true;
        return false;
    }
}

void ExpertPeers::hint(int layer, const int *experts, size_t count) {
    if (failed_) {
        return;
    }
    try {
        for (size_t h = 0; h < remotes_.size(); ++h) {
            std::vector<int32_t> owned;
            for (size_t i = 0; i < count; ++i) {
                if (expert_owner(layer, experts[i], shares_) == static_cast<int>(h) + 1) {
                    owned.push_back(experts[i]);
                }
            }
            if (!owned.empty()) {
                remotes_[h]->connected.link->send({{"type", "hint"}, {"layer", layer}, {"experts", owned}});
                ++remotes_[h]->hints;
            }
        }
    } catch (const std::exception &) {
        // A broken link fails the next row's dispatch; a hint only reads ahead.
    }
}

Json ExpertPeers::measure_links(int count, size_t bytes) {
    Json result = Json::array();
    std::vector<uint8_t> data(bytes, 0);
    for (auto &remote : remotes_) {
        std::vector<double> samples;
        for (int i = 0; i < count; ++i) {
            const auto start = Clock::now();
            remote->connected.link->send({{"type", "ping"}, {"t", static_cast<double>(i)}}, {{data.data(), data.size()}});
            reply(*remote->connected.link, remote->payload, "pong");
            samples.push_back(milliseconds(start));
        }
        std::sort(samples.begin(), samples.end());
        result.push_back({{"node", remote->helper.node.name}, {"kind", remote->connected.endpoint.kind}, {"bytes", bytes},
                          {"count", count}, {"median_ms", samples[samples.size() / 2]},
                          {"p90_ms", samples[std::min(samples.size() - 1, samples.size() * 9 / 10)]}});
    }
    return result;
}

Json ExpertPeers::statistics() {
    Json result = Json::array();
    for (size_t h = 0; h < remotes_.size(); ++h) {
        Remote &remote = *remotes_[h];
        Json own = nullptr;
        if (!failed_) {
            try {
                remote.connected.link->send({{"type", "experts_stats"}});
                own = reply(*remote.connected.link, remote.payload, "experts_stats").value("statistics", Json(nullptr));
            } catch (const std::exception &) {
            }
        }
        result.push_back({{"node", remote.helper.node.name}, {"share", shares_[h + 1]},
                          {"endpoint", {{"host", remote.connected.endpoint.host}, {"kind", remote.connected.endpoint.kind}}},
                          {"requests", remote.requests}, {"experts", remote.experts}, {"hints", remote.hints},
                          {"wait_ms", remote.wait_ms},
                          {"server_ms", remote.server_ms}, {"loaded", remote.loaded}, {"helper", own}});
    }
    return {{"coordinator_share", shares_[0]}, {"helpers", result}, {"error", error_.empty() ? Json(nullptr) : Json(error_)}};
}
} // namespace eqt::cluster
