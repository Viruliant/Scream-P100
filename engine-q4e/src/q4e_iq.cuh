// q4e_iq.cuh (12 Dec 2026): IQ3_S and IQ4_XS expert rows, for Unsloth's UD-Q3_K_XL of Qwen4-35B-A3B (its gate/up experts are
// IQ3_S in layers 0-23 and IQ4_XS in layers 24-39; down experts Q4_K, dense matrices Q8_0 as in UD-Q4_K_XL). The values are
// ggml's (ggml-common.h block_iq3_s / block_iq4_xs, dequantize_row_iq3_s / dequantize_row_iq4_xs, MIT); the grid below is ggml's
// iq3s_grid and iq4_lut8 is ggml's get_int_from_table_16 (MIT). Every sum is f32.
//
// IQ4_XS superblocks stay as in the file (136 bytes: d | scales_h | scales_l[4] | qs[128]). IQ3_S superblocks are moved at the
// load into 112 bytes so a quarter's bytes come in aligned loads (repack_iq3s in q4e.cu): qs[64] | signs[32] | qh[8] |
// scales[4] | d | pad 2 (the file's order is d | qs | qh | signs | scales, 110 bytes).
//
// ISTA's GSQ-RCO IQ3_S (15 Dec 2026) adds IQ3_XXS / IQ2_XXS / IQ2_XS / IQ2_S / IQ1_M expert rows: their card layouts and the
// repacks are q4e_repack.hpp, their grids (ggml's iq3xxs_grid / iq3s_grid / iq2xxs_grid / ksigns_iq2xs / iq2xs_grid / iq2s_grid /
// iq1s_grid, MIT) the generated q4e_iq2.cuh below -- iq3s_grid moved there 15 Dec (M2b) so the bit-match test checks it byte for
// byte too. As everywhere here the scales are factored out of the dot (acc += db * a, a the signed-grid dot with x): the same
// values as ggml's dequantize_row_iq3_xxs / _iq2_xxs / _iq2_xs / _iq2_s / _iq1_m / _iq3_s, the nix/q4e_test/iq2_bitmatch.cpp host
// test checks the decode triples against ggml's own functions bit for bit.
#pragma once
#include "q4e_repack.hpp"

namespace q4e {

#include "q4e_iq2.cuh"   // generated grids (nix/q4e_test/gen_iq2_tables.py from ggml-common.h); do not edit by hand

// the strides and offsets are q4e_repack.hpp's (IQ3S_*, IQ4XS_*, IQ3XXS_*, ...) -- that header is included above

// a superblock's stride on the card, by type (q4e_repack.hpp above)
__host__ __device__ constexpr int iqsb(int t) {
    return t == T_IQ3_S   ? IQ3S_SB
           : t == T_IQ4_XS ? IQ4XS_SB
           : t == T_IQ3_XXS ? IQ3XXS_SB
           : t == T_IQ2_XXS ? IQ2XXS_SB
           : t == T_IQ2_XS  ? IQ2XS_SB
           : t == T_IQ2_S   ? IQ2S_SB
           : t == T_IQ1_M   ? IQ1M_SB
           : 0;
}

// g_iq3s_grid (ggml's iq3s_grid: 512 rows of 4 magnitudes, odd 1..15, one byte each) lives in the generated q4e_iq2.cuh
// above -- moved there 15 Dec (M2b) so nix/q4e_test/iq2_bitmatch.cpp checks it against ggml's table byte for byte.

// kvalues_iq4nl as the bytes of 4 words
constexpr uint32_t IQ4T0 = 0xBFAD9881u, IQ4T1 = 0xF6EADDCFu, IQ4T2 = 0x26190D01u, IQ4T3 = 0x71594535u;
// kvalues_iq4nl[v] for one index v < 16
__device__ __forceinline__ int iq4_kv(uint32_t v) {
    const uint32_t lo = __byte_perm(IQ4T0, IQ4T1, v & 7), hi = __byte_perm(IQ4T2, IQ4T3, v & 7);
    return (int) (int8_t) ((v & 8 ? hi : lo) & 0xFF);
}
// the 8 nibbles of w through kvalues_iq4nl (ggml's get_int_from_table_16): lo = the low nibbles' values (bytes 0..3 of w), hi =
// the high nibbles' values, each as 4 int8 bytes in order
__device__ __forceinline__ void iq4_lut8(uint32_t w, uint32_t& lo, uint32_t& hi) {
    const uint32_t q = w & 0x77777777u, sel = 0x32103210u | ((w & 0x88888888u) >> 1);
    const uint32_t t0 = __byte_perm(__byte_perm(IQ4T0, IQ4T1, q), __byte_perm(IQ4T2, IQ4T3, q), sel);
    const uint32_t t1 = __byte_perm(__byte_perm(IQ4T0, IQ4T1, q >> 16), __byte_perm(IQ4T2, IQ4T3, q >> 16), sel >> 16);
    lo = __byte_perm(t0, t1, 0x6420);
    hi = __byte_perm(t0, t1, 0x7531);
}
// 4 int8 bytes as exact floats (s8x4 of q4e_kern.cuh, here for the files included before it)
__device__ __forceinline__ float4 iq_s8x4(uint32_t w) {
    const uint32_t u = w ^ 0x80808080u;
    const float b = 8388608.f + 128.f;
    return make_float4(__int_as_float(__byte_perm(u, 0x4B000000u, 0x7650)) - b, __int_as_float(__byte_perm(u, 0x4B000000u, 0x7651)) - b,
                       __int_as_float(__byte_perm(u, 0x4B000000u, 0x7652)) - b, __int_as_float(__byte_perm(u, 0x4B000000u, 0x7653)) - b);
}
// the 4 magnitudes of IQ3_S grid row g with the signs of bits 0..3 of s: 4 int8 bytes (magnitudes >= 1: no carry between bytes)
__device__ __forceinline__ uint32_t iq3_signed(uint32_t g, uint32_t s) {
    const uint32_t m = (((s & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
    return (g ^ m) + (m & 0x01010101u);
}
__device__ __forceinline__ uint32_t iq3_grid(uint32_t i) { return __ldg(&g_iq3s_grid[i]); }

// the five of ISTA's IQ3_S (15 Dec 2026). f16 bits to float
__device__ __forceinline__ float iq_hf(uint32_t u) {
    __half_raw hr;
    hr.x = (unsigned short) u;
    return __half2float(__half(hr));
}
// 8 sign bits as 8 byte masks (bit l set -> 0xFF in byte l of the uint64): two 4-bit spreads of iq3_signed's, the high nibble's
// << 32; the positions i + 7 k of a nibble's bits are all distinct, so the products carry nowhere
__device__ __forceinline__ uint64_t iq2_smask(uint32_t s) {
    const uint64_t lo = ((uint64_t) ((s & 0xFu) * 0x00204081u)) & 0x01010101u;
    const uint64_t hi = (((uint64_t) ((s >> 4) & 0xFu) * 0x00204081u) & 0x01010101u) << 32;
    return (lo | hi) * 0xFFu;
}
// 8 grid magnitudes (the grids' bytes are 8..43: never 0, never a carry out) with mask m's sign bits: 8 int8 bytes, iq3_signed's
// trick a byte wider
__device__ __forceinline__ uint64_t iq2_signed(uint64_t g, uint64_t m) {
    return (g ^ m) + (m & 0x0101010101010101ull);
}

// a quarter (64 values: 32-value blocks 2 q and 2 q + 1) of a superblock as loaded
template <int TY>
struct IQQ;
template <>
struct IQQ<T_IQ4_XS> {
    uint2 hd;        // d | scales_h, scales_l
    uint32_t w[8];   // the two blocks' 16 qs bytes each
};
template <>
struct IQQ<T_IQ3_S> {
    uint4 qs;   // the two blocks' 8 qs bytes each
    uint2 sg;   // their 4 sign bytes each
    uint4 tl;   // qh[8] | scales[4] | d | pad
};
template <>
struct IQQ<T_IQ3_XXS> {
    uint4 qs;    // the quarter's 16 qs bytes (the two blocks' 8 each)
    uint2 aux;   // the two blocks' aux32 scale+sign words
    uint32_t d;  // d's bits
};
// the five (q4e_repack.hpp's card layouts). The 72- and 88-byte strides are only 8-aligned: uint2 / uint32 loads there, uint4
// where the stride is 16 (80, 64, 112). d and the scale / qh pairs are u16 loads
template <>
struct IQQ<T_IQ2_XXS> {
    uint2 q0, q1;   // the quarter's 16 qs bytes: block 2 q's idx[4] | aux[4], then 2 q + 1's
    uint32_t d;     // d's bits
};
template <>
struct IQQ<T_IQ2_XS> {
    uint4 qs;     // the quarter's 8 qs words (16 bytes)
    uint32_t sc;  // the two blocks' scale bytes (u16)
    uint32_t d;
};
template <>
struct IQQ<T_IQ2_S> {
    uint32_t q0, q1;   // block 2 q's and 2 q + 1's 4 idx bytes each
    uint32_t s0, s1;   // their 4 sign bytes each
    uint32_t qh;       // the two blocks' qh bytes (u16)
    uint32_t sc;       // the two blocks' scale bytes (u16)
    uint32_t d;
};
template <>
struct IQQ<T_IQ1_M> {
    uint2 qs;     // the quarter's 8 qs bytes (block 2 q's 4, then 2 q + 1's 4)
    uint32_t qh;  // the two blocks' 4 qh bytes
    uint32_t sc;  // sc[q]'s bits (u16)
    uint32_t d;   // d's bits (u16)
};
template <int TY>
__device__ __forceinline__ void iq_qload(const uint8_t* __restrict__ b, int q, IQQ<TY>& r) {
    if constexpr (TY == T_IQ4_XS) {   // 8-byte aligned superblocks
        r.hd = __ldg((const uint2*) b);
        const uint8_t* p = b + 8 + 32 * q;
#pragma unroll
        for (int k = 0; k < 4; ++k) *(uint2*) &r.w[2 * k] = __ldg((const uint2*) (p + 8 * k));
    } else if constexpr (TY == T_IQ3_S) {
        r.qs = __ldg((const uint4*) (b + IQ3S_QS + 16 * q));
        r.sg = __ldg((const uint2*) (b + IQ3S_SG + 8 * q));
        r.tl = __ldg((const uint4*) (b + IQ3S_QH));
    } else if constexpr (TY == T_IQ3_XXS) {
        r.qs = __ldg((const uint4*) (b + IQ3XXS_QS + 16 * q));
        r.aux = __ldg((const uint2*) (b + IQ3XXS_AUX + 8 * q));
        r.d = (uint32_t) __ldg((const unsigned short*) (b + IQ3XXS_D));
    } else if constexpr (TY == T_IQ2_XXS) {
        const uint2 q0 = __ldg((const uint2*) (b + IQ2XXS_QS + 16 * q)), q1 = __ldg((const uint2*) (b + IQ2XXS_QS + 16 * q + 8));
        r.q0 = q0, r.q1 = q1;
        r.d = (uint32_t) __ldg((const unsigned short*) (b + IQ2XXS_D));
    } else if constexpr (TY == T_IQ2_XS) {
        r.qs = __ldg((const uint4*) (b + IQ2XS_QS + 16 * q));
        r.sc = (uint32_t) __ldg((const unsigned short*) (b + IQ2XS_SC + 2 * q));
        r.d = (uint32_t) __ldg((const unsigned short*) (b + IQ2XS_D));
    } else if constexpr (TY == T_IQ2_S) {
        r.q0 = __ldg((const uint32_t*) (b + IQ2S_QS + 8 * q)), r.q1 = __ldg((const uint32_t*) (b + IQ2S_QS + 8 * q + 4));
        r.s0 = __ldg((const uint32_t*) (b + IQ2S_QS + 32 + 8 * q)), r.s1 = __ldg((const uint32_t*) (b + IQ2S_QS + 32 + 8 * q + 4));
        r.qh = (uint32_t) __ldg((const unsigned short*) (b + IQ2S_QH + 2 * q));
        r.sc = (uint32_t) __ldg((const unsigned short*) (b + IQ2S_SC + 2 * q));
        r.d = (uint32_t) __ldg((const unsigned short*) (b + IQ2S_D));
    } else {   // T_IQ1_M
        r.qs = __ldg((const uint2*) (b + IQ1M_QS + 8 * q));
        r.qh = __ldg((const uint32_t*) (b + IQ1M_QH + 4 * q));
        r.sc = (uint32_t) __ldg((const unsigned short*) (b + IQ1M_SC + 2 * q));
        r.d = (uint32_t) __ldg((const unsigned short*) (b + IQ1M_D));
    }
}
__device__ __forceinline__ uint32_t iq_byte(uint32_t w, int i) { return (w >> (8 * i)) & 0xFFu; }
// the quarter's dot with x[0..63] (its values in order); the same sums in every kernel that uses it. SG: IQ3_S's grid from gs
// (a block's copy in shared memory) instead of global memory (the same values)
template <int TY, bool SG = false>
__device__ __forceinline__ float iq_qdot(const IQQ<TY>& r, int q, const float* xq, const uint32_t* gs = nullptr) {
    if constexpr (TY == T_IQ4_XS) {
        __half_raw dr;
        dr.x = (unsigned short) (r.hd.x & 0xFFFFu);
        const float d = __half2float(__half(dr));
        const uint32_t sh = r.hd.x >> 16;
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int ib = 2 * q + i;
            const int ls = (int) (((r.hd.y >> (8 * (ib >> 1) + 4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t lo, hi;
                iq4_lut8(r.w[4 * i + k], lo, hi);
                const float4 fl = iq_s8x4(lo), fh = iq_s8x4(hi);
                const float4 xa = *(const float4*) (xq + 32 * i + 4 * k), xb = *(const float4*) (xq + 32 * i + 16 + 4 * k);
                a += fl.x * xa.x, a += fh.x * xb.x;
                a += fl.y * xa.y, a += fh.y * xb.y;
                a += fl.z * xa.z, a += fh.z * xb.z;
                a += fl.w * xa.w, a += fh.w * xb.w;
            }
            acc += d * (float) (ls - 32) * a;
        }
        return acc;
    } else if constexpr (TY == T_IQ3_S) {   // IQ3_S
        __half_raw dr;
        dr.x = (unsigned short) (r.tl.w & 0xFFFFu);
        const float d = __half2float(__half(dr));
        const uint32_t scb = iq_byte(r.tl.z, q);
        const uint32_t qsw[4] = {r.qs.x, r.qs.y, r.qs.z, r.qs.w};
        const uint32_t qhw = q < 2 ? r.tl.x : r.tl.y;
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t qh = iq_byte(qhw, 2 * (q & 1) + i);
            const uint32_t sw = i ? r.sg.y : r.sg.x;
            float a = 0.f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t w = qsw[2 * i + (l >> 1)];
                const uint32_t i1 = iq_byte(w, 2 * (l & 1)) | ((qh << (8 - 2 * l)) & 256u);
                const uint32_t i2 = iq_byte(w, 2 * (l & 1) + 1) | ((qh << (7 - 2 * l)) & 256u);
                const uint32_t g1 = SG ? gs[i1] : iq3_grid(i1), g2 = SG ? gs[i2] : iq3_grid(i2);
                const uint32_t s = iq_byte(sw, l);
                const float4 f1 = iq_s8x4(iq3_signed(g1, s)), f2 = iq_s8x4(iq3_signed(g2, s >> 4));
                const float4 xa = *(const float4*) (xq + 32 * i + 8 * l), xb = *(const float4*) (xq + 32 * i + 8 * l + 4);
                a += f1.x * xa.x, a += f2.x * xb.x;
                a += f1.y * xa.y, a += f2.y * xb.y;
                a += f1.z * xa.z, a += f2.z * xb.z;
                a += f1.w * xa.w, a += f2.w * xb.w;
            }
            acc += d * (float) (1 + 2 * (int) ((scb >> (4 * i)) & 0xFu)) * a;
        }
        return acc;
    } else if constexpr (TY == T_IQ3_XXS) {   // IQ3_XXS: one aux32 a 32-block -- db = d (0.5 + aux >> 28) 0.5, ggml's
        // dequantize_row_iq3_xxs; two grid lookups a group (qs[2 l], qs[2 l + 1]), the group's signs the aux's 7 l field
        // through ksigns_iq2xs. SG: the grid from gs (the block's copy in shared memory) instead of global memory
        const float d = iq_hf(r.d);
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t aw = i ? r.aux.y : r.aux.x;
            const float db = d * (0.5f + (float) (aw >> 28)) * 0.5f;
            const uint32_t wa = i ? r.qs.z : r.qs.x, wb = i ? r.qs.w : r.qs.y;
            float a = 0.f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t w = (l < 2 ? wa : wb) >> (8 * (2 * l & 3));
                const uint32_t b1 = w & 0xFFu, b2 = (w >> 8) & 0xFFu;
                const uint32_t g1 = SG ? gs[b1] : __ldg(&g_iq3xxs_grid[b1]);
                const uint32_t g2 = SG ? gs[b2] : __ldg(&g_iq3xxs_grid[b2]);
                const uint32_t s = __ldg(&g_ksigns_iq2xs[(aw >> (7 * l)) & 127u]);
                const float4 f1 = iq_s8x4(iq3_signed(g1, s)), f2 = iq_s8x4(iq3_signed(g2, s >> 4));
                const float4 xa = *(const float4*) (xq + 32 * i + 8 * l), xb = *(const float4*) (xq + 32 * i + 8 * l + 4);
                a += f1.x * xa.x, a += f1.y * xa.y, a += f1.z * xa.z, a += f1.w * xa.w;
                a += f2.x * xb.x, a += f2.y * xb.y, a += f2.z * xb.z, a += f2.w * xb.w;
            }
            acc += db * a;
        }
        return acc;
    } else if constexpr (TY == T_IQ2_XXS) {
        // one scale nibble a block (the aux word's top): db = d (0.5 + nib) 0.25, ggml's dequantize_row_iq2_xxs
        const float d = iq_hf(r.d);
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t iw = i ? r.q1.x : r.q0.x, aw = i ? r.q1.y : r.q0.y;
            const float db = d * (0.5f + (float) (aw >> 28)) * 0.25f;
            float a = 0.f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = __ldg(&g_iq2xxs_grid[(iw >> (8 * l)) & 0xFFu]);
                const uint64_t sg = iq2_signed(g, iq2_smask(__ldg(&g_ksigns_iq2xs[(aw >> (7 * l)) & 127])));
                const float4 f0 = iq_s8x4((uint32_t) sg), f1 = iq_s8x4((uint32_t) (sg >> 32));
                const float4 xa = *(const float4*) (xq + 32 * i + 8 * l), xb = *(const float4*) (xq + 32 * i + 8 * l + 4);
                a += f0.x * xa.x, a += f0.y * xa.y, a += f0.z * xa.z, a += f0.w * xa.w;
                a += f1.x * xb.x, a += f1.y * xb.y, a += f1.z * xb.z, a += f1.w * xb.w;
            }
            acc += db * a;
        }
        return acc;
    } else if constexpr (TY == T_IQ2_XS) {
        // two scale nibbles a block (db[l / 2]), one qs word a group: idx = w & 511, signs = ksigns[w >> 9]
        const float d = iq_hf(r.d);
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t wa = i ? r.qs.z : r.qs.x, wb = i ? r.qs.w : r.qs.y;
            const uint32_t scb = (r.sc >> (8 * i)) & 0xFFu;
            const float db0 = d * (0.5f + (float) (scb & 0xFu)) * 0.25f, db1 = d * (0.5f + (float) (scb >> 4)) * 0.25f;
            float a0 = 0.f, a1 = 0.f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t w = (l < 2 ? wa : wb) >> (16 * (l & 1));   // word l of the block: wa holds words 4 i, 4 i + 1, wb 4 i + 2, 4 i + 3
                const uint64_t g = __ldg(&g_iq2xs_grid[w & 511u]);
                const uint64_t sg = iq2_signed(g, iq2_smask(__ldg(&g_ksigns_iq2xs[w >> 9])));
                const float4 f0 = iq_s8x4((uint32_t) sg), f1 = iq_s8x4((uint32_t) (sg >> 32));
                const float4 xa = *(const float4*) (xq + 32 * i + 8 * l), xb = *(const float4*) (xq + 32 * i + 8 * l + 4);
                float a = 0.f;
                a += f0.x * xa.x, a += f0.y * xa.y, a += f0.z * xa.z, a += f0.w * xa.w;
                a += f1.x * xb.x, a += f1.y * xb.y, a += f1.z * xb.z, a += f1.w * xb.w;
                if (l < 2) a0 += a;
                else a1 += a;
            }
            acc += db0 * a0 + db1 * a1;
        }
        return acc;
    } else if constexpr (TY == T_IQ2_S) {
        // IQ2_S's explicit sign bytes a group, idx = qs[l] | (qh << (8 - 2 l) & 0x300), two scale nibbles a block
        const float d = iq_hf(r.d);
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t iw = i ? r.q1 : r.q0, sw = i ? r.s1 : r.s0;
            const uint32_t qhb = (r.qh >> (8 * i)) & 0xFFu, scb = (r.sc >> (8 * i)) & 0xFFu;
            const float db0 = d * (0.5f + (float) (scb & 0xFu)) * 0.25f, db1 = d * (0.5f + (float) (scb >> 4)) * 0.25f;
            float a0 = 0.f, a1 = 0.f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = ((iw >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
                const uint64_t g = __ldg(&g_iq2s_grid[idx]);
                const uint64_t sg = iq2_signed(g, iq2_smask((sw >> (8 * l)) & 0xFFu));
                const float4 f0 = iq_s8x4((uint32_t) sg), f1 = iq_s8x4((uint32_t) (sg >> 32));
                const float4 xa = *(const float4*) (xq + 32 * i + 8 * l), xb = *(const float4*) (xq + 32 * i + 8 * l + 4);
                float a = 0.f;
                a += f0.x * xa.x, a += f0.y * xa.y, a += f0.z * xa.z, a += f0.w * xa.w;
                a += f1.x * xb.x, a += f1.y * xb.y, a += f1.z * xb.z, a += f1.w * xb.w;
                if (l < 2) a0 += a;
                else a1 += a;
            }
            acc += db0 * a0 + db1 * a1;
        }
        return acc;
    } else {   // T_IQ1_M: y = dl (grid + delta), the grid's bytes -1, 0, 1, delta +- 0.125 from the qh bits
        const float d = iq_hf(r.d);
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t qw = i ? r.qs.y : r.qs.x, qhw = (r.qh >> (16 * i)) & 0xFFFFu;
            const float dl1 = d * (float) (2 * ((int) ((r.sc >> (6 * i)) & 7u) + 1));
            const float dl2 = d * (float) (2 * ((int) ((r.sc >> (6 * i + 3)) & 7u) + 1));
            float a1 = 0.f, a2 = 0.f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t qb = (qw >> (8 * g)) & 0xFFu, qhb = (qhw >> (8 * (g >> 1))) & 0xFFu;
                const uint32_t idx = qb | ((qhb << (8 - 4 * (g & 1))) & 0x700u);
                const float delta = (qhb & (g & 1 ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
                const int8_t* gp = &g_iq1s[idx * 8];
                const float* xg = xq + 32 * i + 8 * g;
                float a = 0.f;
#pragma unroll
                for (int j8 = 0; j8 < 8; ++j8) a += ((float) gp[j8] + delta) * xg[j8];
                if (g < 2) a1 += a;
                else a2 += a;
            }
            acc += dl1 * a1 + dl2 * a2;
        }
        return acc;
    }
}
template <int TY>
__device__ __forceinline__ float iq_dot64(const uint8_t* __restrict__ b, int q, const float* __restrict__ x) {
    IQQ<TY> r;
    iq_qload<TY>(b, q, r);
    return iq_qdot<TY>(r, q, x);
}
// block ib (32 values) with x[0..31]: the first-version kernels' groups of 32 (dot32)
template <int TY>
__device__ __forceinline__ float iq_blk32(const uint8_t* __restrict__ b, int ib, const float* __restrict__ x) {
    const int q = ib >> 1, i = ib & 1;
    if constexpr (TY == T_IQ4_XS) {
        const float d = h2f(b);
        const int sh = (int) __ldg(b + 2) | ((int) __ldg(b + 3) << 8);
        const int ls = ((__ldg(b + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t lo, hi;
            iq4_lut8(*(const uint32_t*) (b + 8 + 32 * q + 16 * i + 4 * k), lo, hi);
            const float4 fl = iq_s8x4(lo), fh = iq_s8x4(hi);
            a += fl.x * x[4 * k] + fh.x * x[16 + 4 * k] + fl.y * x[4 * k + 1] + fh.y * x[17 + 4 * k] + fl.z * x[4 * k + 2] +
                 fh.z * x[18 + 4 * k] + fl.w * x[4 * k + 3] + fh.w * x[19 + 4 * k];
        }
        return d * (float) (ls - 32) * a;
    } else if constexpr (TY == T_IQ3_S) {
        const float d = h2f(b + IQ3S_D);
        const int sc = (__ldg(b + IQ3S_SC + q) >> (4 * i)) & 0xF;
        const uint8_t* qs = b + IQ3S_QS + 8 * ib;
        const uint32_t qh = __ldg(b + IQ3S_QH + ib);
        float a = 0.f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = iq3_grid(__ldg(qs + 2 * l) | ((qh << (8 - 2 * l)) & 256u));
            const uint32_t g2 = iq3_grid(__ldg(qs + 2 * l + 1) | ((qh << (7 - 2 * l)) & 256u));
            const uint32_t s = __ldg(b + IQ3S_SG + 4 * ib + l);
            const float4 f1 = iq_s8x4(iq3_signed(g1, s)), f2 = iq_s8x4(iq3_signed(g2, s >> 4));
            a += f1.x * x[8 * l] + f1.y * x[8 * l + 1] + f1.z * x[8 * l + 2] + f1.w * x[8 * l + 3] + f2.x * x[8 * l + 4] +
                 f2.y * x[8 * l + 5] + f2.z * x[8 * l + 6] + f2.w * x[8 * l + 7];
        }
        return d * (float) (1 + 2 * sc) * a;
    } else if constexpr (TY == T_IQ3_XXS) {
        const float d = h2f(b + IQ3XXS_D);
        const uint32_t aw = *(const uint32_t*) (b + IQ3XXS_AUX + 4 * ib);
        const float db = d * (0.5f + (float) (aw >> 28)) * 0.5f;
        const uint8_t* qs = b + IQ3XXS_QS + 8 * ib;
        float a = 0.f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = __ldg(&g_iq3xxs_grid[__ldg(qs + 2 * l)]);
            const uint32_t g2 = __ldg(&g_iq3xxs_grid[__ldg(qs + 2 * l + 1)]);
            const uint32_t s = __ldg(&g_ksigns_iq2xs[(aw >> (7 * l)) & 127u]);
            const float4 f1 = iq_s8x4(iq3_signed(g1, s)), f2 = iq_s8x4(iq3_signed(g2, s >> 4));
            a += f1.x * x[8 * l] + f1.y * x[8 * l + 1] + f1.z * x[8 * l + 2] + f1.w * x[8 * l + 3] + f2.x * x[8 * l + 4] +
                 f2.y * x[8 * l + 5] + f2.z * x[8 * l + 6] + f2.w * x[8 * l + 7];
        }
        return db * a;
    } else if constexpr (TY == T_IQ2_XXS) {
        const float d = h2f(b + IQ2XXS_D);
        const uint32_t iw = *(const uint32_t*) (b + IQ2XXS_QS + 8 * ib), aw = *(const uint32_t*) (b + IQ2XXS_QS + 8 * ib + 4);
        const float db = d * (0.5f + (float) (aw >> 28)) * 0.25f;
        float a = 0.f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = __ldg(&g_iq2xxs_grid[(iw >> (8 * l)) & 0xFFu]);
            const uint64_t sg = iq2_signed(g, iq2_smask(__ldg(&g_ksigns_iq2xs[(aw >> (7 * l)) & 127])));
            const float4 f0 = iq_s8x4((uint32_t) sg), f1 = iq_s8x4((uint32_t) (sg >> 32));
            a += f0.x * x[8 * l] + f0.y * x[8 * l + 1] + f0.z * x[8 * l + 2] + f0.w * x[8 * l + 3] + f1.x * x[8 * l + 4] +
                 f1.y * x[8 * l + 5] + f1.z * x[8 * l + 6] + f1.w * x[8 * l + 7];
        }
        return db * a;
    } else if constexpr (TY == T_IQ2_XS) {
        const float d = h2f(b + IQ2XS_D);
        const uint16_t* w = (const uint16_t*) (b + IQ2XS_QS + 8 * ib);
        const uint32_t scb = __ldg(b + IQ2XS_SC + ib);
        const float db0 = d * (0.5f + (float) (scb & 0xFu)) * 0.25f, db1 = d * (0.5f + (float) (scb >> 4)) * 0.25f;
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t wl = w[l];
            const uint64_t g = __ldg(&g_iq2xs_grid[wl & 511u]);
            const uint64_t sg = iq2_signed(g, iq2_smask(__ldg(&g_ksigns_iq2xs[wl >> 9])));
            const float4 f0 = iq_s8x4((uint32_t) sg), f1 = iq_s8x4((uint32_t) (sg >> 32));
            float a = 0.f;
            a += f0.x * x[8 * l] + f0.y * x[8 * l + 1] + f0.z * x[8 * l + 2] + f0.w * x[8 * l + 3] + f1.x * x[8 * l + 4] +
                 f1.y * x[8 * l + 5] + f1.z * x[8 * l + 6] + f1.w * x[8 * l + 7];
            if (l < 2) a0 += a;
            else a1 += a;
        }
        return db0 * a0 + db1 * a1;
    } else if constexpr (TY == T_IQ2_S) {
        const float d = h2f(b + IQ2S_D);
        const uint8_t* qs = b + IQ2S_QS + 4 * ib, *sg = b + IQ2S_QS + 32 + 4 * ib;
        const uint32_t qhb = __ldg(b + IQ2S_QH + ib), scb = __ldg(b + IQ2S_SC + ib);
        const float db0 = d * (0.5f + (float) (scb & 0xFu)) * 0.25f, db1 = d * (0.5f + (float) (scb >> 4)) * 0.25f;
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((uint32_t) __ldg(qs + l)) | ((qhb << (8 - 2 * l)) & 0x300u);
            const uint64_t g = __ldg(&g_iq2s_grid[idx]);
            const uint64_t s8 = iq2_signed(g, iq2_smask(__ldg(sg + l)));
            const float4 f0 = iq_s8x4((uint32_t) s8), f1 = iq_s8x4((uint32_t) (s8 >> 32));
            float a = 0.f;
            a += f0.x * x[8 * l] + f0.y * x[8 * l + 1] + f0.z * x[8 * l + 2] + f0.w * x[8 * l + 3] + f1.x * x[8 * l + 4] +
                 f1.y * x[8 * l + 5] + f1.z * x[8 * l + 6] + f1.w * x[8 * l + 7];
            if (l < 2) a0 += a;
            else a1 += a;
        }
        return db0 * a0 + db1 * a1;
    } else {   // T_IQ1_M
        const float d = h2f(b + IQ1M_D);
        const uint8_t* qs = b + IQ1M_QS + 4 * ib, *qh = b + IQ1M_QH + 2 * ib;
        const uint32_t scw = (uint32_t) *(const uint16_t*) (b + IQ1M_SC + 2 * (ib >> 1));
        const float dl1 = d * (float) (2 * ((int) ((scw >> (6 * (ib & 1))) & 7u) + 1));
        const float dl2 = d * (float) (2 * ((int) ((scw >> (6 * (ib & 1) + 3)) & 7u) + 1));
        float a1 = 0.f, a2 = 0.f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t qb = __ldg(qs + g), qhb = __ldg(qh + (g >> 1));
            const uint32_t idx = qb | ((qhb << (8 - 4 * (g & 1))) & 0x700u);
            const float delta = (qhb & (g & 1 ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            const int8_t* gp = &g_iq1s[idx * 8];
            const float* xg = x + 8 * g;
            float a = 0.f;
#pragma unroll
            for (int j8 = 0; j8 < 8; ++j8) a += ((float) gp[j8] + delta) * xg[j8];
            if (g < 2) a1 += a;
            else a2 += a;
        }
        return dl1 * a1 + dl2 * a2;
    }
}

}  // namespace q4e
