// eqt-pack: expert packs (native/expert_pack.h) for GGUF models; the operations are in native/pack_ops.h.
//
//   eqt-pack build  MODEL PACK  copies the experts into a new pack; MODEL is untouched (needs the pack's size free).
//   eqt-pack move   MODEL PACK  moves them layer by layer, checked before each layer's model blocks are released;
//                               an interrupted move resumes. Linux and Android only.
//   eqt-pack unpack MODEL PACK  writes the experts back: MODEL is then byte-identical to the file before the move.
//   eqt-pack verify MODEL PACK  checks the pack against MODEL's layout and every layer's checksum.
//   eqt-pack sha256 MODEL PACK  SHA-256 of MODEL as it was before the move, with its experts read from the pack.
//   eqt-pack status MODEL PACK  what exists beside MODEL (none, moving, unpacking, packed, copied, foreign).
#include "pack_ops.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char **argv) {
    const char *commands[] = {"build", "move", "unpack", "verify", "sha256", "status"};
    if (argc != 4 || std::none_of(std::begin(commands), std::end(commands), [&](const char *c) { return std::strcmp(argv[1], c) == 0; })) {
        std::cerr << "Usage: eqt-pack build|move|unpack|verify|sha256|status MODEL.gguf PACK\n";
        return 2;
    }
    try {
        const std::string command = argv[1], model = argv[2], pack = argv[3];
        const std::string result = command == "build"    ? eqt::pack_build(model, pack)
                                   : command == "move"   ? eqt::pack_move(model, pack)
                                   : command == "unpack" ? eqt::pack_unpack(model, pack)
                                   : command == "verify" ? eqt::pack_verify(model, pack)
                                   : command == "sha256" ? eqt::pack_sha256(model, pack)
                                                         : eqt::pack_status(model, pack);
        std::cout << result << '\n';
    } catch (const eqt::PackStopped &) {
        std::cerr << "eqt-pack: stopped by EQT_PACK_STOP_AFTER" << std::endl;
        return 3;
    } catch (const std::exception &error) {
        std::cerr << "eqt-pack: " << error.what() << '\n';
        return 1;
    }
}
