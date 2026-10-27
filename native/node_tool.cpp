// A cluster node from the command line: serves layer windows of one model to the devices that pair with it. The
// pairing QR code is printed in the terminal; scan it with Equity on the coordinating phone.
#include "cluster.h"
#include "qrcodegen.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {
std::atomic<bool> stop_requested{false};

void print_qr(const std::string &text) {
    const auto code = qrcodegen::QrCode::encodeText(text.c_str(), qrcodegen::QrCode::Ecc::LOW);
    const int border = 2;
    // Two modules per character row (upper and lower half blocks). Light modules are drawn, dark ones left blank:
    // a dark terminal then shows dark modules on a light field, as printed codes are.
    const auto light = [&](int x, int y) {
        return x < 0 || y < 0 || x >= code.getSize() || y >= code.getSize() || !code.getModule(x, y);
    };
    for (int y = -border; y < code.getSize() + border; y += 2) {
        std::string row;
        for (int x = -border; x < code.getSize() + border; ++x) {
            const bool top = light(x, y), bottom = light(x, y + 1);
            row += top && bottom ? "█" : top ? "▀" : bottom ? "▄" : " ";
        }
        std::cout << row << '\n';
    }
    std::cout << std::flush;
}

std::string marker_hash(const std::string &model) {
    std::ifstream marker(model + ".sha256");
    std::string hash;
    marker >> hash;
    return hash.size() == 64 ? hash : std::string();
}

// adb reverse makes each USB-connected phone's localhost:phone_port reach this computer's port over its cable;
// returns how many phones got the tunnel. The phone side is not the node port: a phone that shares itself listens there.
int adb_reverse(int phone_port, int port) {
#ifdef _WIN32
    FILE *list = _popen("adb devices", "r");
#else
    FILE *list = popen("adb devices", "r");
#endif
    if (!list) {
        return 0;
    }
    std::vector<std::string> serials;
    char line[512];
    while (std::fgets(line, sizeof(line), list)) {
        std::string text = line;
        const size_t tab = text.find('\t');
        if (tab != std::string::npos && text.compare(tab + 1, 6, "device") == 0) {
            serials.push_back(text.substr(0, tab));
        }
    }
#ifdef _WIN32
    _pclose(list);
#else
    pclose(list);
#endif
    int done = 0;
    for (const auto &serial : serials) {
        // Serials are adb's own output: letters, digits, dots, colons.
        if (serial.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.:-_") != std::string::npos) {
            continue;
        }
        const std::string command = "adb -s " + serial + " reverse tcp:" + std::to_string(phone_port) + " tcp:" + std::to_string(port);
#ifdef _WIN32
        done += std::system((command + " > NUL 2>&1").c_str()) == 0;
#else
        done += std::system((command + " > /dev/null 2>&1").c_str()) == 0;
#endif
    }
    return done;
}

int usage() {
    std::cerr << "Usage: eqt-node --model MODEL.gguf [--sha256 HEX] [--pack PACK.eqtpack] [--state DIR] [--name NAME]\n"
                 "                [--port PORT] [--threads N] [--gpu] [--adb-reverse] [--uri-file PATH]\n"
                 "Serves layer windows of MODEL to paired Equity devices. Without --sha256 the hash is read from\n"
                 "MODEL.sha256. --gpu keeps the windows' shared weights and KV cache on this computer's GPU (a CUDA\n"
                 "build). --adb-reverse also offers the USB link to phones connected to this computer.\n";
    return 2;
}
} // namespace

int main(int argc, char **argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    std::string model, sha256, pack, state = "equity-node", name, uri_file;
    int port = eqt::cluster::default_port;
    int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency() / 2));
    bool reverse = false, gpu = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(arg + " needs a value");
            }
            return argv[++i];
        };
        try {
            if (arg == "--model") model = value();
            else if (arg == "--sha256") sha256 = value();
            else if (arg == "--pack") pack = value();
            else if (arg == "--state") state = value();
            else if (arg == "--name") name = value();
            else if (arg == "--port") port = std::stoi(value());
            else if (arg == "--threads") threads = std::stoi(value());
            else if (arg == "--uri-file") uri_file = value();
            else if (arg == "--adb-reverse") reverse = true;
            else if (arg == "--gpu") gpu = true;
            else return usage();
        } catch (const std::exception &error) {
            std::cerr << error.what() << '\n';
            return usage();
        }
    }
    if (model.empty()) {
        return usage();
    }
    try {
        if (sha256.empty()) {
            sha256 = marker_hash(model);
        }
        if (sha256.size() != 64) {
            throw std::runtime_error("Give the model's SHA-256 with --sha256 (no " + model + ".sha256 marker)");
        }
        if (name.empty()) {
#ifdef _WIN32
            const char *host = std::getenv("COMPUTERNAME");
#else
            const char *host = std::getenv("HOSTNAME");
#endif
            name = host && *host ? host : "Equity node";
        }
        eqt::cluster::NodeServer::Config config;
        config.state_dir = state;
        config.name = name;
        config.port = port;
        config.threads = threads;
        config.gpu_weights = gpu;
        if (gpu) {
            const eqt::Json device = eqt::gpu_device();
            if (device.is_null()) {
                throw std::runtime_error("--gpu needs a build with the CUDA backend (EQT_CUDA) and a GPU");
            }
            std::cout << "GPU: " << device.at("name").get<std::string>() << ", "
                      << (device.at("memory_free_bytes").get<uint64_t>() >> 20) << " MiB free\n";
        }
        config.models.push_back({sha256, model, pack, std::filesystem::file_size(model)});
#ifdef _WIN32
        config.device = {{"platform", "windows"}, {"kind", "computer"}};
#elif defined(__ANDROID__)
        config.device = {{"platform", "android"}, {"kind", "phone"}};
#else
        config.device = {{"platform", "linux"}, {"kind", "computer"}};
#endif
        std::atomic<bool> show_offer{true};
        config.on_event = [&](const eqt::Json &event) {
            std::cout << "[" << event.value("event", std::string()) << "] " << event.dump() << std::endl;
            if (event.value("event", std::string()) == "disconnected") {
                show_offer = true;
            }
        };
        eqt::cluster::NodeServer server(std::move(config));
        server.start();
        // The tunnel goes to the port the node got (another program may hold the configured one); on the phones it
        // listens one above, never on the port a phone's own node uses.
        port = server.port();
        if (reverse) {
            if (const int phones = adb_reverse(port + 1, port); phones > 0) {
                server.set_extra_endpoints({{"127.0.0.1", port + 1, "usb"}});
                std::cout << "USB link through adb reverse for " << phones << " phone(s)\n";
            } else {
                std::cerr << "adb reverse failed: no phone connected over USB with debugging allowed\n";
            }
        }
        std::signal(SIGINT, [](int) { stop_requested = true; });
        size_t paired = server.paired().size();
        // adb drops reverse tunnels when a phone's USB connection or adbd restarts: renewed every 20 s.
        auto renewed = std::chrono::steady_clock::now();
        while (!stop_requested) {
            if (reverse && std::chrono::steady_clock::now() - renewed > std::chrono::seconds(20)) {
                adb_reverse(port + 1, port);
                renewed = std::chrono::steady_clock::now();
            }
            if (show_offer.exchange(false) || server.paired().size() != paired) {
                paired = server.paired().size();
                const auto offer = server.offer();
                const std::string uri = offer.uri();
                std::cout << "\nEquity node \"" << offer.name << "\" (" << server.status().at("node_id").get<std::string>()
                          << ") serves " << std::filesystem::path(model).filename().string() << "\n";
                std::cout << "Scan this code with Equity (Devices > Add a device) to pair a phone:\n\n";
                print_qr(uri);
                std::cout << "\n" << uri << "\n";
                for (const auto &endpoint : offer.endpoints) {
                    std::cout << "  " << endpoint.kind << "  " << endpoint.host << ":" << endpoint.port << "\n";
                }
                std::cout << "Paired coordinators: " << paired << ". Ctrl+C stops the node.\n" << std::flush;
                if (!uri_file.empty()) {
                    std::ofstream(uri_file, std::ios::trunc) << uri << '\n';
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        server.stop();
    } catch (const std::exception &error) {
        std::cerr << "eqt-node: " << error.what() << '\n';
        return 1;
    }
}
