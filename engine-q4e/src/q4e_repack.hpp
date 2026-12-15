// q4e_repack.hpp (15 Dec 2026): ISTA's GSQ-RCO IQ3_S expert types -- IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M -- and IQ3_S / IQ4_XS
// (Unsloth's UD-Q3_K_XL, 12 Dec) as they are stored on the card. Each file superblock is moved into a fixed stride with the scale
// bytes together, so a quarter's bytes come in aligned loads (the IQ3_S precedent, q4e_iq.cuh). The repacks are pure C++17: q4e.cu
// runs them at the load, and the host bit-match test (nix/q4e_test/iq2_bitmatch.cpp) runs the same functions against ggml's
// dequantize_row_iq3_xxs / _iq2_xxs / _iq2_xs / _iq2_s / _iq1_m / _iq3_s (third_party/llama.cpp, MIT) -- one code, no divergence.
//
// Card layouts (superblock strides; the file sizes are 98 / 66 / 74 / 82 / 56 / 110 bytes):
//   IQ3_XXS 112: qs[64] | aux[32] | d | pad 14          (file: d | qs[96], qs[64..95] being the 8 aux32 scale+sign words)
//   IQ2_XXS  72: qs[64] | d | pad 6                (file: d | qs[64], the qs being 32 uint16)
//   IQ2_XS   80: qs[64] | scales[8] | d | pad 6    (file: d | qs[64] | scales[8])
//   IQ2_S    88: qs[64] | qh[8] | scales[8] | d | pad 6
//             (file: d | qs[64] | qh[8] | scales[8]; the file's qs holds the 32 quant bytes then the 32 sign bytes, kept as is)
//   IQ1_M    64: qs[32] | qh[16] | scales[8] | d | pad 6
//             (file: qs | qh | scales, no d; d is unpacked from the scales' high nibbles:
//              (sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000), the f16 ggml's dequant reads)
//   IQ3_S   112: qs[64] | signs[32] | qh[8] | scales[4] | d | pad 2
//             (file: d | qs | qh | signs | scales, 110 bytes -- 12 Dec, q4e_iq.cuh's decode reads this layout)
//   IQ4_XS  136: the file's own layout (d | scales_h | scales_l[4] | qs[128]) -- repack_iq returns it unchanged (12 Dec)
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4e {

constexpr int IQ3XXS_SB = 112, IQ3XXS_QS = 0, IQ3XXS_AUX = 64, IQ3XXS_D = 96, IQ3XXS_FILE = 98;
constexpr int IQ2XXS_SB = 72, IQ2XXS_QS = 0, IQ2XXS_D = 64, IQ2XXS_FILE = 66;
constexpr int IQ2XS_SB = 80, IQ2XS_QS = 0, IQ2XS_SC = 64, IQ2XS_D = 72, IQ2XS_FILE = 74;
constexpr int IQ2S_SB = 88, IQ2S_QS = 0, IQ2S_QH = 64, IQ2S_SC = 72, IQ2S_D = 80, IQ2S_FILE = 82;
constexpr int IQ1M_SB = 64, IQ1M_QS = 0, IQ1M_QH = 32, IQ1M_SC = 48, IQ1M_D = 56, IQ1M_FILE = 56;
constexpr int IQ3S_SB = 112, IQ3S_QS = 0, IQ3S_SG = 64, IQ3S_QH = 96, IQ3S_SC = 104, IQ3S_D = 108, IQ3S_FILE = 110;
constexpr int IQ4XS_SB = 136, IQ4XS_FILE = 136;

inline std::vector<uint8_t> repack_iq3_xxs(const std::vector<uint8_t>& in) {
    if (in.size() % IQ3XXS_FILE) throw std::runtime_error("q4e: IQ3_XXS bytes not whole superblocks");
    const size_t n = in.size() / IQ3XXS_FILE;
    std::vector<uint8_t> out(n * IQ3XXS_SB, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* s = in.data() + IQ3XXS_FILE * i;
        uint8_t* d = out.data() + IQ3XXS_SB * i;
        std::memcpy(d + IQ3XXS_QS, s + 2, 64);        // the 64 quant bytes
        std::memcpy(d + IQ3XXS_AUX, s + 66, 32);      // the 8 aux32 scale+sign words
        std::memcpy(d + IQ3XXS_D, s, 2);
    }
    return out;
}

inline std::vector<uint8_t> repack_iq2_xxs(const std::vector<uint8_t>& in) {
    if (in.size() % IQ2XXS_FILE) throw std::runtime_error("q4e: IQ2_XXS bytes not whole superblocks");
    const size_t n = in.size() / IQ2XXS_FILE;
    std::vector<uint8_t> out(n * IQ2XXS_SB, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* s = in.data() + IQ2XXS_FILE * i;
        uint8_t* d = out.data() + IQ2XXS_SB * i;
        std::memcpy(d + IQ2XXS_QS, s + 2, 64);
        std::memcpy(d + IQ2XXS_D, s, 2);
    }
    return out;
}

inline std::vector<uint8_t> repack_iq2_xs(const std::vector<uint8_t>& in) {
    if (in.size() % IQ2XS_FILE) throw std::runtime_error("q4e: IQ2_XS bytes not whole superblocks");
    const size_t n = in.size() / IQ2XS_FILE;
    std::vector<uint8_t> out(n * IQ2XS_SB, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* s = in.data() + IQ2XS_FILE * i;
        uint8_t* d = out.data() + IQ2XS_SB * i;
        std::memcpy(d + IQ2XS_QS, s + 2, 64);
        std::memcpy(d + IQ2XS_SC, s + 66, 8);
        std::memcpy(d + IQ2XS_D, s, 2);
    }
    return out;
}

inline std::vector<uint8_t> repack_iq2_s(const std::vector<uint8_t>& in) {
    if (in.size() % IQ2S_FILE) throw std::runtime_error("q4e: IQ2_S bytes not whole superblocks");
    const size_t n = in.size() / IQ2S_FILE;
    std::vector<uint8_t> out(n * IQ2S_SB, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* s = in.data() + IQ2S_FILE * i;
        uint8_t* d = out.data() + IQ2S_SB * i;
        std::memcpy(d + IQ2S_QS, s + 2, 64);
        std::memcpy(d + IQ2S_QH, s + 66, 8);
        std::memcpy(d + IQ2S_SC, s + 74, 8);
        std::memcpy(d + IQ2S_D, s, 2);
    }
    return out;
}

inline std::vector<uint8_t> repack_iq1_m(const std::vector<uint8_t>& in) {
    if (in.size() % IQ1M_FILE) throw std::runtime_error("q4e: IQ1_M bytes not whole superblocks");
    const size_t n = in.size() / IQ1M_FILE;
    std::vector<uint8_t> out(n * IQ1M_SB, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* s = in.data() + IQ1M_FILE * i;
        uint8_t* d = out.data() + IQ1M_SB * i;
        std::memcpy(d + IQ1M_QS, s, 32);
        std::memcpy(d + IQ1M_QH, s + 32, 16);
        std::memcpy(d + IQ1M_SC, s + 48, 8);
        const uint16_t* sc = (const uint16_t*) (s + 48);
        const uint16_t dh = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        std::memcpy(d + IQ1M_D, &dh, 2);
    }
    return out;
}

// IQ3_S superblocks (110 bytes: d | qs[64] | qh[8] | signs[32] | scales[4]) into q4e's 112 (qs | signs | qh | scales | d | pad 2,
// q4e_iq.cuh): a quarter's bytes in aligned loads. Moved here from q4e.cu (15 Dec, M2b) so the host bit-match test runs this very
// function -- one code, no divergence.
inline std::vector<uint8_t> repack_iq3s(const std::vector<uint8_t>& in) {
    if (in.size() % IQ3S_FILE) throw std::runtime_error("q4e: IQ3_S bytes not whole superblocks");
    const size_t n = in.size() / IQ3S_FILE;
    std::vector<uint8_t> out(n * IQ3S_SB, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* s = in.data() + IQ3S_FILE * i;
        uint8_t* d = out.data() + IQ3S_SB * i;
        std::memcpy(d + IQ3S_QS, s + 2, 64);
        std::memcpy(d + IQ3S_SG, s + 74, 32);
        std::memcpy(d + IQ3S_QH, s + 66, 8);
        std::memcpy(d + IQ3S_SC, s + 106, 4);
        std::memcpy(d + IQ3S_D, s, 2);
    }
    return out;
}

// any of the six by type (q4e.cu at the load). The ids are ggml's (GGML_TYPE_IQ3_XXS 18, IQ2_XXS 16, IQ2_XS 17, IQ2_S 22,
// IQ1_M 29 = q4e_kern.cuh's T_*): spelled out here because this header is included before that enum and the host bit-match test
// includes it alone. IQ3_S keeps its own repack_iq3s (above; q4e.cu special-cases it at the load); IQ4_XS (23) is its file layout
// already -- returned unchanged, as 12 Dec's load did before repack_iq existed (M2b: the iqxt catch-all must not throw on it).
inline std::vector<uint8_t> repack_iq(int type, const std::vector<uint8_t>& in) {
    switch (type) {
        case 16: return repack_iq2_xxs(in);
        case 17: return repack_iq2_xs(in);
        case 18: return repack_iq3_xxs(in);
        case 22: return repack_iq2_s(in);
        case 23: return in;
        case 29: return repack_iq1_m(in);
        default: throw std::runtime_error("q4e: repack_iq: not one of the IQ types " + std::to_string(type));
    }
}

}  // namespace q4e