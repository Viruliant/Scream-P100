// M2 (docs/IQ3_S_Q4E_PLAN.md), extended by M2b (15 Dec): ISTA's GSQ-RCO IQ3_S expert types -- IQ3_XXS / IQ2_XXS / IQ2_XS /
// IQ2_S / IQ1_M, plus IQ3_S itself and the dense IQ4_XS -- decoded from q4e's repacked card layouts bit-identically to ggml's
// dequantize_row_iq3_xxs / _iq3_s / _iq2_xxs / _iq2_xs / _iq2_s / _iq1_m / _iq4_xs (third_party/llama.cpp, MIT, copied verbatim
// below as the ground truth). Host-only: no GPU, no build system, no engine impact.
//
// Three things are checked per type, on edge-case and random superblocks:
//   1. the repack (q4e_repack.hpp, the same code q4e.cu runs at the load) moves the file bytes where the card layout says
//      (IQ4_XS: the file layout is the card layout, repack_iq returns it unchanged);
//   2. the generated grids (q4e_iq2.cuh) are ggml's tables byte for byte (iq1s_grid unpacked from its uint64 form);
//   3. decoding the card -- the values in the order iq_qdot / iq_dec produce them, the signs through iq2_smask / iq2_signed /
//      iq3_signed (q4e_iq.cuh's tricks, duplicated here) -- gives the same 256 floats, bit for bit, as ggml's dequantize of the
//      file block.
//
// Build + run (from the repo root):
//   g++ -std=c++17 -Wall -I engine-q4e/src -I third_party/llama.cpp/ggml/src nix/q4e_test/iq2_bitmatch.cpp -o /tmp/iq2_bitmatch
//   /tmp/iq2_bitmatch
//
// Expected: "OK: 7 types, N superblocks each, bit-identical" and exit 0.

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"   // the block structs + the grids, both sections in one include (C flavour: plain typedefs, static tables)

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "q4e_repack.hpp"

#define GGML_RESTRICT __restrict

// ---- the ground truth: ggml's fp16 -> fp32 (ggml-impl.h) and the seven dequantizers (ggml-quants.c), verbatim (MIT)

static inline uint32_t fp32_from_bits(uint32_t w) {
    union {
        uint32_t as_bits;
        float as_value;
    } fp32;
    fp32.as_bits = w;
    return fp32.as_value;
}

static inline uint32_t fp32_to_bits(float f) {
    union {
        float as_value;
        uint32_t as_bits;
    } fp32;
    fp32.as_value = f;
    return fp32.as_bits;
}

static inline float ggml_compute_fp16_to_fp32(ggml_half h) {
    const uint32_t w = (uint32_t) h << 16;
    const uint32_t sign = w & UINT32_C(0x80000000);
    const uint32_t two_w = w + w;

    const uint32_t exp_offset = UINT32_C(0xE0) << 23;
    const float exp_scale = 0x1.0p-112f;
    const float normalized_value = fp32_from_bits((two_w >> 4) + exp_offset) * exp_scale;

    const uint32_t magic_mask = UINT32_C(126) << 23;
    const float magic_bias = 0.5f;
    const float denormalized_value = fp32_from_bits((two_w >> 17) | magic_mask) - magic_bias;

    const uint32_t denormalized_cutoff = UINT32_C(1) << 27;
    const uint32_t result = sign |
        (two_w < denormalized_cutoff ? fp32_to_bits(denormalized_value) : fp32_to_bits(normalized_value));
    return fp32_from_bits(result);
}

#define GGML_FP16_TO_FP32(x) ggml_compute_fp16_to_fp32(x)

void dequantize_row_iq2_xxs(const block_iq2_xxs * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    for (int i = 0; i < nb; i++) {

        const float d = GGML_FP16_TO_FP32(x[i].d);

        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(aux32, x[i].qs + 4*ib32, 2*sizeof(uint32_t));
            const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> 7*l) & 127];
                for (int j = 0; j < 8; ++j) {
                    y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    }
}

void dequantize_row_iq2_xs(const block_iq2_xs * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;

    float db[2];

    for (int i = 0; i < nb; i++) {

        const float d = GGML_FP16_TO_FP32(x[i].d);

        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (x[i].qs[4*ib32 + l] & 511));
                const uint8_t  signs = ksigns_iq2xs[x[i].qs[4*ib32 + l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    y[j] = db[l/2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    }
}

void dequantize_row_iq2_s(const block_iq2_s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;

    float db[2];

    for (int i = 0; i < nb; i++) {

        const float d = GGML_FP16_TO_FP32(x[i].d);
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint8_t * signs = qs + QK_K/8;

        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const float dl = db[l/2];
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

void dequantize_row_iq1_m(const block_iq1_m * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;

    float delta[4];
    uint16_t idx[4];

    iq1m_scale_t scale;

    for (int i = 0; i < nb; i++) {

        const uint16_t * sc = (const uint16_t *)x[i].scales;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const float d = GGML_FP16_TO_FP32(scale.f16);

        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;

        for (int ib = 0; ib < QK_K/32; ++ib) {
            const float dl1 = d * (2*((sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1);
            const float dl2 = d * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1);

            idx[0] = qs[0] | ((qh[0] << 8) & 0x700);
            idx[1] = qs[1] | ((qh[0] << 4) & 0x700);
            idx[2] = qs[2] | ((qh[1] << 8) & 0x700);
            idx[3] = qs[3] | ((qh[1] << 4) & 0x700);
            delta[0] = qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[1] = qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[2] = qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[3] = qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 2; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl1 * (grid[j] + delta[l]);
                }
                y += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl2 * (grid[j] + delta[l]);
                }
                y += 8;
            }
            qs += 4;
            qh += 2;
        }
    }
}

void dequantize_row_iq3_xxs(const block_iq3_xxs * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;

    uint32_t aux32;

    for (int i = 0; i < nb; i++) {

        const float d = GGML_FP16_TO_FP32(x[i].d);
        const uint8_t * qs = x[i].qs;
        const uint8_t * scales_and_signs = qs + QK_K/4;

        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(&aux32, scales_and_signs + 4*ib32, sizeof(uint32_t));
            const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t  signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
                const uint8_t * grid1 = (const uint8_t *)(iq3xxs_grid + qs[2*l+0]);
                const uint8_t * grid2 = (const uint8_t *)(iq3xxs_grid + qs[2*l+1]);
                for (int j = 0; j < 4; ++j) {
                    y[j+0] = db * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    y[j+4] = db * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

void dequantize_row_iq3_s(const block_iq3_s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;

    for (int i = 0; i < nb; i++) {

        const float d = GGML_FP16_TO_FP32(x[i].d);
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint8_t * signs = x[i].signs;

        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const float db1 = d * (1 + 2*(x[i].scales[ib32/2] & 0xf));
            const float db2 = d * (1 + 2*(x[i].scales[ib32/2] >>  4));
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[0] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[0] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j+0] = db1 * grid1[j] * (signs[l] & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    y[j+4] = db1 * grid2[j] * (signs[l] & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[1] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[1] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j+0] = db2 * grid1[j] * (signs[l] & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    y[j+4] = db2 * grid2[j] * (signs[l] & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }
}

void dequantize_row_iq4_xs(const block_iq4_xs * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;

    for (int i = 0; i < nb; i++) {

        const uint8_t * qs = x[i].qs;

        const float d = GGML_FP16_TO_FP32(x[i].d);

        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = ((x[i].scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((x[i].scales_h >> 2*ib) & 3) << 4);
            const float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j+ 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
                y[j+16] = dl * kvalues_iq4nl[qs[j] >>  4];
            }
            y  += 32;
            qs += 16;
        }
    }
}

// ---- the q4e side: the generated grids (q4e_iq2.cuh, __device__ stripped for the host) and the sign trick (q4e_iq.cuh)

namespace q4e {
#define __device__
#include "q4e_iq2.cuh"
#undef __device__
}  // namespace q4e

// iq2_smask / iq2_signed, verbatim from q4e_iq.cuh (the __device__ annotation is the only difference)
static inline uint64_t iq2_smask(uint32_t s) {
    const uint64_t lo = ((uint64_t) ((s & 0xFu) * 0x00204081u)) & 0x01010101u;
    const uint64_t hi = (((uint64_t) ((s >> 4) & 0xFu) * 0x00204081u) & 0x01010101u) << 32;
    return (lo | hi) * 0xFFu;
}
static inline uint64_t iq2_signed(uint64_t g, uint64_t m) {
    return (g ^ m) + (m & 0x0101010101010101ull);
}
// iq3_signed, verbatim from q4e_iq.cuh: the 4 magnitudes of an IQ3_S / IQ3_XXS grid row g with the signs of bits 0..3 of s
// (the grids' bytes are >= 1: no carry between bytes, so (g ^ m) + (m & 0x01010101) is exact -- checked exhaustively below)
static inline uint32_t iq3_signed(uint32_t g, uint32_t s) {
    const uint32_t m = (((s & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
    return (g ^ m) + (m & 0x01010101u);
}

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

// the file block sizes must be ggml's block sizes (the repacks read the file as ggml's blocks)
static_assert(sizeof(block_iq2_xxs) == q4e::IQ2XXS_FILE, "iq2_xxs file size");
static_assert(sizeof(block_iq2_xs) == q4e::IQ2XS_FILE, "iq2_xs file size");
static_assert(sizeof(block_iq3_xxs) == q4e::IQ3XXS_FILE, "iq3_xxs file size");
static_assert(sizeof(block_iq3_s) == q4e::IQ3S_FILE, "iq3_s file size");
static_assert(sizeof(block_iq2_s) == q4e::IQ2S_FILE, "iq2_s file size");
static_assert(sizeof(block_iq4_xs) == q4e::IQ4XS_FILE, "iq4_xs file size");
static_assert(sizeof(block_iq1_m) == q4e::IQ1M_FILE, "iq1_m file size");

// ---- the card decodes: the 256 values in order, the signs through the trick (the kernel's path), y = db * (signed grid)

static void card_iq2_xxs(const uint8_t* c, float* y) {
    const float d = ggml_compute_fp16_to_fp32((uint16_t) c[q4e::IQ2XXS_D] | ((uint16_t) c[q4e::IQ2XXS_D + 1] << 8));
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t aw = 0;
        for (int t = 0; t < 4; ++t) aw |= (uint32_t) c[8 * ib + 4 + t] << (8 * t);
        const float db = d * (0.5f + (float) (aw >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = q4e::g_iq2xxs_grid[c[8 * ib + l]];
            const uint64_t s8 = iq2_signed(g, iq2_smask(ksigns_iq2xs[(aw >> (7 * l)) & 127]));
            for (int j = 0; j < 8; ++j) y[32 * ib + 8 * l + j] = db * (float) (int8_t) ((s8 >> (8 * j)) & 0xFFu);
        }
    }
}

static void card_iq2_xs(const uint8_t* c, float* y) {
    const float d = ggml_compute_fp16_to_fp32((uint16_t) c[q4e::IQ2XS_D] | ((uint16_t) c[q4e::IQ2XS_D + 1] << 8));
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t sc = c[q4e::IQ2XS_SC + ib];
        const float db0 = d * (0.5f + (float) (sc & 0xFu)) * 0.25f, db1 = d * (0.5f + (float) (sc >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint32_t w = (uint32_t) c[8 * ib + 2 * l] | ((uint32_t) c[8 * ib + 2 * l + 1] << 8);
            const uint64_t g = q4e::g_iq2xs_grid[w & 511u];
            const uint64_t s8 = iq2_signed(g, iq2_smask(ksigns_iq2xs[w >> 9]));
            const float dl = l < 2 ? db0 : db1;
            for (int j = 0; j < 8; ++j) y[32 * ib + 8 * l + j] = dl * (float) (int8_t) ((s8 >> (8 * j)) & 0xFFu);
        }
    }
}

static void card_iq2_s(const uint8_t* c, float* y) {
    const float d = ggml_compute_fp16_to_fp32((uint16_t) c[q4e::IQ2S_D] | ((uint16_t) c[q4e::IQ2S_D + 1] << 8));
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t qhb = c[q4e::IQ2S_QH + ib], sc = c[q4e::IQ2S_SC + ib];
        const float db0 = d * (0.5f + (float) (sc & 0xFu)) * 0.25f, db1 = d * (0.5f + (float) (sc >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((uint32_t) c[4 * ib + l]) | ((qhb << (8 - 2 * l)) & 0x300u);
            const uint64_t g = q4e::g_iq2s_grid[idx];
            const uint64_t s8 = iq2_signed(g, iq2_smask(c[q4e::IQ2S_QS + 32 + 4 * ib + l]));
            const float dl = l < 2 ? db0 : db1;
            for (int j = 0; j < 8; ++j) y[32 * ib + 8 * l + j] = dl * (float) (int8_t) ((s8 >> (8 * j)) & 0xFFu);
        }
    }
}

static void card_iq1_m(const uint8_t* c, float* y) {
    const uint16_t* sc = (const uint16_t*) (c + q4e::IQ1M_SC);
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = ggml_compute_fp16_to_fp32(scale.f16);
    for (int ib = 0; ib < 8; ++ib) {
        const float dl1 = d * (2 * ((int) ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1));
        const float dl2 = d * (2 * ((int) ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1));
        for (int g = 0; g < 4; ++g) {
            const uint32_t qb = c[4 * ib + g], qhb = c[q4e::IQ1M_QH + 2 * ib + (g >> 1)];
            const uint32_t idx = qb | ((qhb << (8 - 4 * (g & 1))) & 0x700u);
            const float delta = (qhb & (g & 1 ? 0x80u : 0x08u)) ? -IQ1S_DELTA : IQ1S_DELTA;
            const int8_t* gp = &q4e::g_iq1s[idx * 8];
            const float dl = g < 2 ? dl1 : dl2;
            for (int j = 0; j < 8; ++j) y[32 * ib + 8 * g + j] = dl * ((float) gp[j] + delta);
        }
    }
}

// IQ3_XXS (the 112-byte card, q4e_repack.hpp): qs[64] | aux[32] | d. One aux32 per 32-block, db = d (0.5 + aux >> 28) 0.5,
// the two grid lookups a group (qs[2 l], qs[2 l + 1]), the group's signs the aux's 7 l field through ksigns_iq2xs -- the values
// in the order iq_qdot / iq_dec produce them, the signs through iq3_signed (the kernel's path), y = db * (signed grid)
static void card_iq3_xxs(const uint8_t* c, float* y) {
    const float d = ggml_compute_fp16_to_fp32((uint16_t) c[q4e::IQ3XXS_D] | ((uint16_t) c[q4e::IQ3XXS_D + 1] << 8));
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t aw = (uint32_t) c[q4e::IQ3XXS_AUX + 4 * ib] | ((uint32_t) c[q4e::IQ3XXS_AUX + 4 * ib + 1] << 8) |
                            ((uint32_t) c[q4e::IQ3XXS_AUX + 4 * ib + 2] << 16) | ((uint32_t) c[q4e::IQ3XXS_AUX + 4 * ib + 3] << 24);
        const float db = d * (0.5f + (float) (aw >> 28)) * 0.5f;
        const uint8_t* qs = c + q4e::IQ3XXS_QS + 8 * ib;
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = q4e::g_iq3xxs_grid[qs[2 * l]], g2 = q4e::g_iq3xxs_grid[qs[2 * l + 1]];
            const uint32_t sb = ksigns_iq2xs[(aw >> (7 * l)) & 127];
            const uint32_t v1 = iq3_signed(g1, sb), v2 = iq3_signed(g2, sb >> 4);
            for (int j = 0; j < 4; ++j) {
                y[32 * ib + 8 * l + j] = db * (float) (int8_t) ((v1 >> (8 * j)) & 0xFFu);
                y[32 * ib + 8 * l + 4 + j] = db * (float) (int8_t) ((v2 >> (8 * j)) & 0xFFu);
            }
        }
    }
}

// IQ3_S (the 112-byte card, q4e_repack.hpp): qs[64] | signs[32] | qh[8] | scales[4] | d. One qh byte and four sign bytes per
// 32-block, the scale a nibble pair over two blocks, the grid index qs[2 l] | ((qh << (8 - 2 l)) & 256) (grid2 the 7 - 2 l one)
static void card_iq3_s(const uint8_t* c, float* y) {
    const float d = ggml_compute_fp16_to_fp32((uint16_t) c[q4e::IQ3S_D] | ((uint16_t) c[q4e::IQ3S_D + 1] << 8));
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t sc = c[q4e::IQ3S_SC + ib / 2];
        const float db = d * (1 + 2 * (float) ((sc >> (4 * (ib & 1))) & 0xFu));
        const uint32_t qh = c[q4e::IQ3S_QH + ib];
        const uint8_t* qs = c + q4e::IQ3S_QS + 8 * ib;
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = q4e::g_iq3s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = q4e::g_iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256u)];
            const uint32_t sb = c[q4e::IQ3S_SG + 4 * ib + l];
            const uint32_t v1 = iq3_signed(g1, sb), v2 = iq3_signed(g2, sb >> 4);
            for (int j = 0; j < 4; ++j) {
                y[32 * ib + 8 * l + j] = db * (float) (int8_t) ((v1 >> (8 * j)) & 0xFFu);
                y[32 * ib + 8 * l + 4 + j] = db * (float) (int8_t) ((v2 >> (8 * j)) & 0xFFu);
            }
        }
    }
}

// IQ4_XS (the file's own layout, 136 bytes: d | scales_h | scales_l[4] | qs[128]; repack_iq returns it unchanged): dl = d
// (ls - 32), the values dl * kvalues_iq4nl[nibbles] -- the same roundings ggml's dequantize_row_iq4_xs and q4e's deq_k_row use
static void card_iq4_xs(const uint8_t* c, float* y) {
    static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const float d = ggml_compute_fp16_to_fp32((uint16_t) c[0] | ((uint16_t) c[1] << 8));
    const int sh = c[2] | (c[3] << 8);
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((c[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t* q = c + 8 + 16 * ib;
        for (int j = 0; j < 16; ++j) {
            y[32 * ib + j] = dl * (float) kv[q[j] & 0xF];
            y[32 * ib + j + 16] = dl * (float) kv[q[j] >> 4];
        }
    }
}

// ---- the superblocks: edge cases first (zeros, all ones, the f16 edges through d / the IQ1_M scales), then random

static std::vector<uint8_t> make_file(int type, int which, std::mt19937& rng) {
    const int file = type == 16 ? q4e::IQ2XXS_FILE : type == 17 ? q4e::IQ2XS_FILE : type == 18 ? q4e::IQ3XXS_FILE
                     : type == 21 ? q4e::IQ3S_FILE : type == 22 ? q4e::IQ2S_FILE : type == 23 ? q4e::IQ4XS_FILE
                     : q4e::IQ1M_FILE;
    std::vector<uint8_t> f(file, 0);
    if (which == 1) std::fill(f.begin(), f.end(), 0xFF);
    else if (which >= 2)
        for (size_t i = 2; i < f.size(); ++i) f[i] = (uint8_t) (rng() & 0xFF);   // random body (the three's d bytes f[0..1] untouched)
    // d's bits: 0 (zero), 0x8000 (-0), the f16 edges, subnormals; for IQ1_M they ride in the scales' high nibbles:
    // d = (sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000), sc little-endian u16s of scales
    const uint16_t ds[] = {0x0000, 0x8000, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x0001, 0x8001};
    if (which >= 2) {
        const uint16_t dh = ds[which - 2];
        if (type == 29) {
            uint8_t* s = f.data() + q4e::IQ1M_SC;
            s[1] = (uint8_t) ((dh & 0xFu) << 4);        // sc[0]'s high nibble: d's bits 0-3
            s[3] = (uint8_t) (((dh >> 4) & 0xFu) << 4);  // sc[1]'s high nibble: d's bits 4-7
            s[5] = (uint8_t) (((dh >> 8) & 0xFu) << 4);  // sc[2]'s bits 4-7: d's bits 8-11
            s[7] = (uint8_t) ((dh >> 12) << 4);          // sc[3]'s high nibble: d's bits 12-15
        } else {
            f[0] = (uint8_t) (dh & 0xFF);
            f[1] = (uint8_t) (dh >> 8);
        }
    }
    return f;
}

int main() {
    std::mt19937 rng(20261215);

    // 0. the generated grids are ggml's, byte for byte
    for (int i = 0; i < 256; ++i) CHECK(q4e::g_iq3xxs_grid[i] == iq3xxs_grid[i], "g_iq3xxs_grid[%d]", i);
    for (int i = 0; i < 512; ++i) CHECK(q4e::g_iq3s_grid[i] == iq3s_grid[i], "g_iq3s_grid[%d]", i);
    for (int i = 0; i < 256; ++i) CHECK(q4e::g_iq2xxs_grid[i] == iq2xxs_grid[i], "g_iq2xxs_grid[%d]", i);
    for (int i = 0; i < 128; ++i) CHECK(q4e::g_ksigns_iq2xs[i] == ksigns_iq2xs[i], "g_ksigns_iq2xs[%d]", i);
    for (int i = 0; i < 512; ++i) CHECK(q4e::g_iq2xs_grid[i] == iq2xs_grid[i], "g_iq2xs_grid[%d]", i);
    for (int i = 0; i < 1024; ++i) CHECK(q4e::g_iq2s_grid[i] == iq2s_grid[i], "g_iq2s_grid[%d]", i);
    for (int i = 0; i < 2048; ++i) {
        const uint64_t v = iq1s_grid[i];
        for (int b = 0; b < 8; ++b) CHECK(q4e::g_iq1s[8 * i + b] == (int8_t) (v >> (8 * b)), "g_iq1s[%d][%d]", i, b);
    }
    // kmask_iq2xs is bit j = 1 << j (the generator's claim q4e_iq.cuh's shifts rely on)
    for (int j = 0; j < 8; ++j) CHECK(kmask_iq2xs[j] == (1u << j), "kmask_iq2xs[%d]", j);

    // 1. the sign trick itself: every sign byte's mask, every magnitude's signed result
    for (uint32_t s = 0; s < 256; ++s) {
        const uint64_t m = iq2_smask(s);
        for (int l = 0; l < 8; ++l)
            CHECK(((m >> (8 * l)) & 0xFFu) == ((s >> l) & 1 ? 0xFFu : 0u), "iq2_smask(%u) byte %d", s, l);
    }
    for (int mag = 8; mag <= 43; ++mag) {
        for (uint32_t s = 0; s < 256; ++s) {
            uint64_t g = 0, m = 0;
            for (int l = 0; l < 8; ++l) { g |= (uint64_t) mag << (8 * l); m |= (uint64_t) (((s >> l) & 1) ? 0xFF : 0) << (8 * l); }
            const uint64_t r = iq2_signed(g, m);
            for (int l = 0; l < 8; ++l) {
                const int want = (s >> l) & 1 ? -mag : mag;
                CHECK((int) (int8_t) ((r >> (8 * l)) & 0xFFu) == want, "iq2_signed mag %d sign %u byte %d", mag, s, l);
            }
        }
    }
    // iq3_signed (the 4-wide trick of IQ3_S / IQ3_XXS): every 4-bit sign's mask, then every magnitude's signed result.
    // The grids' bytes are 1..15 (IQ3_S) and 4..62 (IQ3_XXS) -- checked below to stay inside 1..127, where -mag and +mag
    // both fit an int8 and (g ^ m) + (m & 0x01010101) carries nowhere (mag >= 1: (mag ^ 0xFF) + 1 = 256 - mag <= 255)
    for (uint32_t s = 0; s < 16; ++s) {
        const uint32_t m = (((s & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
        for (int l = 0; l < 4; ++l)
            CHECK(((m >> (8 * l)) & 0xFFu) == ((s >> l) & 1 ? 0xFFu : 0u), "iq3_signed mask(%u) byte %d", s, l);
    }
    for (int i = 0; i < 256; ++i)
        for (int b = 0; b < 4; ++b) {
            const uint32_t byte18 = (q4e::g_iq3xxs_grid[i] >> (8 * b)) & 0xFFu, byte21 = (q4e::g_iq3s_grid[i] >> (8 * b)) & 0xFFu;
            CHECK(byte18 >= 1 && byte18 <= 127, "g_iq3xxs_grid[%d] byte %d = %u out of the trick's range", i, b, byte18);
            CHECK(byte21 >= 1 && byte21 <= 127, "g_iq3s_grid[%d] byte %d = %u out of the trick's range", i, b, byte21);
        }
    for (int mag = 1; mag <= 127; ++mag) {
        for (uint32_t s = 0; s < 16; ++s) {
            uint32_t g = 0;
            for (int l = 0; l < 4; ++l) g |= (uint32_t) mag << (8 * l);
            const uint32_t r = iq3_signed(g, s);
            for (int l = 0; l < 4; ++l) {
                const int want = (s >> l) & 1 ? -mag : mag;
                CHECK((int) (int8_t) ((r >> (8 * l)) & 0xFFu) == want, "iq3_signed mag %d sign %u byte %d", mag, s, l);
            }
        }
    }

    // 2. per type: the repack layout, then the card decode against ggml's dequantize, bit for bit
    struct T { int type; const char* name; int file; int sb; int pad; void (*dec)(const uint8_t*, float*); };
    const T ts[] = {
        {16, "IQ2_XXS", q4e::IQ2XXS_FILE, q4e::IQ2XXS_SB, 6, card_iq2_xxs},
        {17, "IQ2_XS", q4e::IQ2XS_FILE, q4e::IQ2XS_SB, 6, card_iq2_xs},
        {18, "IQ3_XXS", q4e::IQ3XXS_FILE, q4e::IQ3XXS_SB, 14, card_iq3_xxs},
        {21, "IQ3_S", q4e::IQ3S_FILE, q4e::IQ3S_SB, 2, card_iq3_s},
        {22, "IQ2_S", q4e::IQ2S_FILE, q4e::IQ2S_SB, 6, card_iq2_s},
        {23, "IQ4_XS", q4e::IQ4XS_FILE, q4e::IQ4XS_SB, 0, card_iq4_xs},
        {29, "IQ1_M", q4e::IQ1M_FILE, q4e::IQ1M_SB, 6, card_iq1_m},
    };
    int nsb = 0;
    for (const T& t : ts) {
        std::vector<std::vector<uint8_t>> files;
        for (int w = 0; w < 10; ++w) files.push_back(make_file(t.type, w, rng));   // 0 zero, 1 all ones, 2-9 the f16 edges with random bodies
        for (auto& f : files) {
            // IQ3_S keeps its own repack (q4e.cu special-cases it at the load); IQ4_XS's card layout is the file's
            const std::vector<uint8_t> card = t.type == 21 ? q4e::repack_iq3s(f) : q4e::repack_iq(t.type, f);
            CHECK((int) card.size() == t.sb, "%s: card size %zu", t.name, card.size());
            // the layout: the file's bytes where the card says (checked per type below), the pad zero
            switch (t.type) {
                case 16:
                    CHECK(std::memcmp(card.data(), f.data() + 2, 64) == 0, "%s: qs", t.name);
                    CHECK(std::memcmp(card.data() + 64, f.data(), 2) == 0, "%s: d", t.name);
                    break;
                case 17:
                    CHECK(std::memcmp(card.data(), f.data() + 2, 64) == 0, "%s: qs", t.name);
                    CHECK(std::memcmp(card.data() + 64, f.data() + 66, 8) == 0, "%s: scales", t.name);
                    CHECK(std::memcmp(card.data() + 72, f.data(), 2) == 0, "%s: d", t.name);
                    break;
                case 18:
                    CHECK(std::memcmp(card.data(), f.data() + 2, 64) == 0, "%s: qs", t.name);
                    CHECK(std::memcmp(card.data() + 64, f.data() + 66, 32) == 0, "%s: aux", t.name);
                    CHECK(std::memcmp(card.data() + 96, f.data(), 2) == 0, "%s: d", t.name);
                    break;
                case 21:
                    CHECK(std::memcmp(card.data(), f.data() + 2, 64) == 0, "%s: qs", t.name);
                    CHECK(std::memcmp(card.data() + 64, f.data() + 74, 32) == 0, "%s: signs", t.name);
                    CHECK(std::memcmp(card.data() + 96, f.data() + 66, 8) == 0, "%s: qh", t.name);
                    CHECK(std::memcmp(card.data() + 104, f.data() + 106, 4) == 0, "%s: scales", t.name);
                    CHECK(std::memcmp(card.data() + 108, f.data(), 2) == 0, "%s: d", t.name);
                    break;
                case 22:
                    CHECK(std::memcmp(card.data(), f.data() + 2, 64) == 0, "%s: qs", t.name);
                    CHECK(std::memcmp(card.data() + 64, f.data() + 66, 8) == 0, "%s: qh", t.name);
                    CHECK(std::memcmp(card.data() + 72, f.data() + 74, 8) == 0, "%s: scales", t.name);
                    CHECK(std::memcmp(card.data() + 80, f.data(), 2) == 0, "%s: d", t.name);
                    break;
                case 23:   // the file's own layout: repack_iq returns it unchanged
                    CHECK(card.size() == f.size() && std::memcmp(card.data(), f.data(), card.size()) == 0, "%s: identity", t.name);
                    break;
                case 29: {
                    CHECK(std::memcmp(card.data(), f.data(), 32) == 0, "%s: qs", t.name);
                    CHECK(std::memcmp(card.data() + 32, f.data() + 32, 16) == 0, "%s: qh", t.name);
                    CHECK(std::memcmp(card.data() + 48, f.data() + 48, 8) == 0, "%s: scales", t.name);
                    const uint16_t* sc = (const uint16_t*) (f.data() + 48);
                    const uint16_t dh = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
                    CHECK(card[56] == (uint8_t) (dh & 0xFF) && card[57] == (uint8_t) (dh >> 8), "%s: d unpack", t.name);
                    break;
                }
            }
            for (int p = t.sb - t.pad; p < t.sb; ++p) CHECK(card[p] == 0, "%s: pad byte %d", t.name, p);
            // the decode: ggml's dequantize of the file block, then the card, memcmp
            float ref[256], got[256];
            std::memset(ref, 0, sizeof ref);
            std::memset(got, 0, sizeof got);
            switch (t.type) {
                case 16: dequantize_row_iq2_xxs((const block_iq2_xxs*) f.data(), ref, 256); break;
                case 17: dequantize_row_iq2_xs((const block_iq2_xs*) f.data(), ref, 256); break;
                case 18: dequantize_row_iq3_xxs((const block_iq3_xxs*) f.data(), ref, 256); break;
                case 21: dequantize_row_iq3_s((const block_iq3_s*) f.data(), ref, 256); break;
                case 22: dequantize_row_iq2_s((const block_iq2_s*) f.data(), ref, 256); break;
                case 23: dequantize_row_iq4_xs((const block_iq4_xs*) f.data(), ref, 256); break;
                case 29: dequantize_row_iq1_m((const block_iq1_m*) f.data(), ref, 256); break;
            }
            t.dec(card.data(), got);
            if (std::memcmp(ref, got, sizeof ref) != 0) {
                int first = -1;
                for (int v = 0; v < 256; ++v) if (std::memcmp(&ref[v], &got[v], 4) != 0) { first = v; break; }
                CHECK(false, "%s: value %d ref %08x got %08x (d = %04x)", t.name, first,
                      *(uint32_t*) &ref[first], *(uint32_t*) &got[first], *(uint16_t*) f.data());
            }
            ++nsb;
        }
        std::printf("%s: %zu superblocks checked\n", t.name, files.size());
    }

    if (fails) {
        std::printf("FAILURES: %d\n", fails);
        return 1;
    }
    std::printf("OK: 7 types, %d superblocks each, bit-identical\n", nsb / 7);
    return 0;
}