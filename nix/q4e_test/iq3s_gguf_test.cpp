// M1 (docs/IQ3_S_Q4E_PLAN.md): the GGUF reader accepts every tensor of ISTA's
// GSQ-RCO IQ3_S. Host-only: no GPU, no build system, no engine impact.
//
// The GgufMin constructor gtype_info()s every tensor of every shard, so a
// missing type throws here before any assertion runs.
//
// Build + run (from the repo root):
//   g++ -std=c++17 -I engine-q4e/src nix/q4e_test/iq3s_gguf_test.cpp engine-q4e/src/gguf_min.cpp -o /tmp/iq3s_gguf_test
//   /tmp/iq3s_gguf_test /home/5dd578ff/shared/models/gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
//
// Expected once shard 2 (the PLE table) is wired:
//   OK: 912 tensors; IQ1_M=2 IQ2_XXS=4 IQ2_XS=2 IQ2_S=5 IQ3_XXS=16 IQ4_XS=10; PLE found
#include "gguf_min.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>

using namespace q4e;

static int fails = 0;

#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::printf("FAIL: ");                                              \
            std::printf(__VA_ARGS__);                                           \
            std::printf("\n");                                                  \
            ++fails;                                                            \
        }                                                                       \
    } while (0)

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s shard1.gguf\n", argv[0]);
        return 2;
    }
    GgufMin g(argv[1]);   // throws when any tensor type is unknown
    const auto& all = g.all_tensors();

    // 1. every tensor of both shards loaded (911 in shard 1 + the PLE table in shard 2)
    std::printf("tensors: %zu\n", all.size());
    CHECK(all.size() == 912, "expected 912 tensors (911 + PLE), got %zu", all.size());

    // 2. the 19 tensors ISTA quantized to the six types q4e lacked until now (M2b adds IQ3_XXS / IQ4_XS)
    struct Want { const char* name; uint32_t type; };
    const Want want[] = {
        {"blk.1.ffn_gate_exps.weight", G_IQ1_M},
        {"blk.1.ffn_up_exps.weight", G_IQ1_M},
        {"blk.0.ffn_gate_exps.weight", G_IQ2_XXS},
        {"blk.0.ffn_up_exps.weight", G_IQ2_XXS},
        {"blk.2.ffn_gate_exps.weight", G_IQ2_XXS},
        {"blk.2.ffn_up_exps.weight", G_IQ2_XXS},
        {"blk.3.ffn_gate_exps.weight", G_IQ2_XS},
        {"blk.3.ffn_up_exps.weight", G_IQ2_XS},
        {"blk.2.ffn_down_exps.weight", G_IQ2_S},
        {"blk.4.ffn_gate_exps.weight", G_IQ2_S},
        {"blk.4.ffn_up_exps.weight", G_IQ2_S},
        {"blk.22.ffn_gate_exps.weight", G_IQ2_S},
        {"blk.22.ffn_up_exps.weight", G_IQ2_S},
        // M2b (15 Dec): the two types the M5 dry-run crash exposed -- IQ3_XXS gate/up experts, IQ4_XS dense attention
        {"blk.11.ffn_gate_exps.weight", G_IQ3_XXS},
        {"blk.11.ffn_up_exps.weight", G_IQ3_XXS},
        {"blk.0.attn_qkv_gate.weight", G_IQ4_XS},
        {"blk.0.ssm_out.weight", G_IQ4_XS},
        {"blk.3.attn_q.weight", G_IQ4_XS},
        {"blk.27.attn_output.weight", G_IQ4_XS},
    };
    for (const auto& w : want) {
        const GTensor* x = g.find(w.name);
        if (!x) {
            CHECK(false, "%s missing", w.name);
            continue;
        }
        CHECK(x->type == w.type, "%s: type %u, expected %u", w.name, x->type, w.type);
        const GTypeInfo ti = gtype_info(x->type);
        const int64_t n = x->ne[0] * x->ne[1] * x->ne[2] * x->ne[3];
        CHECK(x->nbytes == (size_t) (n / ti.block) * ti.bytes,
              "%s: nbytes %zu inconsistent with {%d,%d}", w.name, x->nbytes, ti.block, ti.bytes);
        std::printf("  %-28s type=%2u dims=[%lld,%lld,%lld] row_bytes=%zu nbytes=%zu\n",
                    w.name, x->type, (long long) x->ne[0], (long long) x->ne[1],
                    (long long) x->ne[2], x->row_bytes(), x->nbytes);
    }

    // 3. census of the new types across all tensors (the M2c audit's numbers: iq3s_tsv.cpp, docs/IQ3_S_Q4E_PLAN.md)
    std::map<uint32_t, int> census;
    for (const auto& kv : all) ++census[kv.second.type];
    CHECK(census[G_IQ1_M] == 2, "IQ1_M count %d != 2", census[G_IQ1_M]);
    CHECK(census[G_IQ2_XXS] == 4, "IQ2_XXS count %d != 4", census[G_IQ2_XXS]);
    CHECK(census[G_IQ2_XS] == 2, "IQ2_XS count %d != 2", census[G_IQ2_XS]);
    CHECK(census[G_IQ2_S] == 5, "IQ2_S count %d != 5", census[G_IQ2_S]);
    CHECK(census[G_IQ3_XXS] == 16, "IQ3_XXS count %d != 16", census[G_IQ3_XXS]);
    CHECK(census[G_IQ4_XS] == 10, "IQ4_XS count %d != 10", census[G_IQ4_XS]);

    // 4. the PLE table, from shard 2 (the Unsloth IQ4_NL symlink)
    const GTensor* ple = g.find("per_layer_token_embd.weight");
    if (!ple) {
        CHECK(false, "per_layer_token_embd.weight missing -- is shard 2 (-00002-of-00002) beside shard 1?");
    } else {
        CHECK(ple->type == G_IQ4_NL, "PLE type %u != %u (IQ4_NL)", ple->type, (uint32_t) G_IQ4_NL);
        CHECK(ple->n_dims == 2 && ple->ne[0] == 128 && ple->ne[1] == 160003584,
              "PLE dims [%lld,%lld] != [128,160003584]", (long long) ple->ne[0], (long long) ple->ne[1]);
        CHECK(ple->row_bytes() == 72, "PLE row_bytes %zu != 72", ple->row_bytes());
        std::printf("  PLE: dims=[%lld,%lld] type=%u row_bytes=%zu nbytes=%.2f GB\n",
                    (long long) ple->ne[0], (long long) ple->ne[1], ple->type,
                    ple->row_bytes(), ple->nbytes / 1e9);
    }

    // 5. metadata the launcher needs (shard 1's header)
    CHECK(g.s("general.architecture") == "qwen4exp", "architecture %s != qwen4exp",
          g.s("general.architecture").c_str());
    for (const char* k : {"qwen4exp.ple.layer_multipliers", "qwen4exp.ple.head_offsets",
                          "qwen4exp.ple.head_vocab_sizes", "qwen4exp.ple.eos_token_id"})
        CHECK(g.has(k), "metadata %s missing", k);
    CHECK(g.ua("qwen4exp.ple.head_offsets").size() == 16, "head_offsets not 16 heads");
    CHECK(g.ua("qwen4exp.ple.head_vocab_sizes").size() == 16, "head_vocab_sizes not 16 heads");

    // 6. the MTP layer: all 30 blk.40.* tensors, every type already known to the reader
    int n40 = 0;
    for (const auto& kv : all)
        if (kv.first.rfind("blk.40.", 0) == 0) ++n40;
    CHECK(n40 == 30, "blk.40.* count %d != 30", n40);

    if (fails) {
        std::printf("NOT OK: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("OK: %zu tensors; IQ1_M=%d IQ2_XXS=%d IQ2_XS=%d IQ2_S=%d IQ3_XXS=%d IQ4_XS=%d; PLE found\n",
                all.size(), census[G_IQ1_M], census[G_IQ2_XXS], census[G_IQ2_XS], census[G_IQ2_S], census[G_IQ3_XXS],
                census[G_IQ4_XS]);
    return 0;
}
