// nix/q4e_test/iq3s_tsv.cpp (15 Dec 2026, M2c — docs/IQ3_S_Q4E_PLAN.md): the GGUF census of the
// GSQ/RCO shape audit. One tab-separated line per tensor -- name, type, ne0, ne1, ne2, row_bytes,
// nbytes -- over the given shard and every "-0000N-of-0000M" shard beside it (gguf_min maps them).
// iq3s_shape_diff.py compares two such censuses. Build + run:
//   g++ -std=c++17 -I engine-q4e/src nix/q4e_test/iq3s_tsv.cpp engine-q4e/src/gguf_min.cpp -o /tmp/iq3s_tsv
//   /tmp/iq3s_tsv /home/5dd578ff/shared/models/gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf > ista.tsv
//   /tmp/iq3s_tsv /home/5dd578ff/shared/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf > unsloth.tsv
#include "gguf_min.hpp"
#include <cstdio>
int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <shard-1.gguf>\n", argv[0]);
        return 2;
    }
    q4e::GgufMin g(argv[1]);
    for (const auto& kv : g.all_tensors()) {
        const q4e::GTensor& t = kv.second;
        std::printf("%s\t%u\t%lld\t%lld\t%lld\t%zu\t%zu\n", t.name.c_str(), t.type,
                    (long long) t.ne[0], (long long) t.ne[1], (long long) t.ne[2], t.row_bytes(), t.nbytes);
    }
    return 0;
}