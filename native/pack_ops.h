#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>

namespace eqt {
// Expert-pack operations (native/expert_pack.h) shared by the eqt-pack tool and the app.
//
//   build   copies the experts into a new pack; the model is untouched (needs the pack's size free).
//   move    moves them layer by layer: a layer is written, re-read from storage and checked against both the packed
//           and the source bytes, recorded in PACK.move, and only then are its ranges in the model deallocated (hole
//           punch). Needs about one layer of free space; an interrupted or cancelled move resumes. Linux and Android.
//   unpack  writes the experts back into the model, last layer first, truncating the pack behind it, and removes the
//           pack: the model is then byte-identical to the file before the move. Resumable, also after a move that
//           stopped part way.
//   verify  checks the pack against the model's layout and every layer's checksum.
//   sha256  SHA-256 of the model as it was before the move, with its experts read from the pack.
//
// Every operation returns a JSON object (text) describing what it did.

struct PackProgress {
    uint64_t done_bytes = 0;  // bytes of the operation's work done, layers finished earlier included
    uint64_t total_bytes = 0;
    int layers_done = 0;
    int layers = 0;
};

struct PackControl {
    // Set from any thread; the operation stops at the next chunk (about 32 experts) with PackCancelled. Whatever was
    // recorded stays valid: a cancelled move or unpack resumes where it stopped.
    const std::atomic<bool> *cancel = nullptr;
    // Called on the operation's thread after each chunk.
    std::function<void(const PackProgress &)> progress;
};

struct PackCancelled : std::runtime_error {
    PackCancelled() : std::runtime_error("The expert pack operation was cancelled") {}
};

// Raised by the EQT_PACK_STOP_AFTER test hook (see pack_ops.cpp).
struct PackStopped : std::runtime_error {
    PackStopped() : std::runtime_error("Stopped by EQT_PACK_STOP_AFTER") {}
};

std::string pack_build(const std::string &model, const std::string &pack, const PackControl &control = {});
std::string pack_move(const std::string &model, const std::string &pack, const PackControl &control = {});
std::string pack_unpack(const std::string &model, const std::string &pack, const PackControl &control = {});
std::string pack_verify(const std::string &model, const std::string &pack, const PackControl &control = {});
std::string pack_sha256(const std::string &model, const std::string &pack, const PackControl &control = {});

// What exists beside `model` for `pack`, without reading any data: "none", "moving" (an interrupted move: the
// recorded layers are holes in the model until it is resumed or unpacked), "unpacking" (an interrupted unpack),
// "packed" (a complete pack whose experts left the model), "copied" (a complete pack beside an intact model) or
// "foreign" (a pack or state that does not belong to this model). The JSON also carries "layers" and "layers_done"
// for moving and unpacking, and "pack_bytes" and "model_bytes" (bytes the move will release) where known.
std::string pack_status(const std::string &model, const std::string &pack);
} // namespace eqt
