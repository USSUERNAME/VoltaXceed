#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace vx::gpu {

struct PfHyperI8sBlk128 {
    float dn;       // dequant scale: decoded = qs[i] * dn
    int8_t qs[128]; // symmetric int8 quantized values in [-127, 127]
};

static_assert(sizeof(PfHyperI8sBlk128) == 132, "PfHyperI8sBlk128 must be 132 bytes");
static_assert(alignof(PfHyperI8sBlk128) == 4, "PfHyperI8sBlk128 must be 4-byte aligned");

inline constexpr bool pf_hyper_i8s_supported(int hch) noexcept {
    return hch > 0 && (hch & 127) == 0;
}

inline constexpr size_t pf_hyper_i8s_bytes(int rows, int hch) noexcept {
    return (rows > 0 && hch > 0 && (hch & 127) == 0)
               ? static_cast<size_t>(rows) * static_cast<size_t>(hch >> 7) * sizeof(PfHyperI8sBlk128)
               : 0ull;
}

inline void pf_pack_hyper_i8s_host(const float* src, void* dst, int rows, int hch) noexcept {
    if (rows <= 0 || hch <= 0 || (hch & 127) != 0) {
        return;
    }

    const int num_blocks_per_row = hch >> 7;
    const int64_t total_blocks = static_cast<int64_t>(rows) * static_cast<int64_t>(num_blocks_per_row);
    PfHyperI8sBlk128* dst_blocks = reinterpret_cast<PfHyperI8sBlk128*>(dst);

    for (int64_t bi = 0; bi < total_blocks; ++bi) {
        const float* blk_src = src + bi * 128;
        float amax = 0.0f;

        for (int i = 0; i < 128; ++i) {
            float v = blk_src[i];
            float av = std::fabs(v);
            if (std::isfinite(av) && av > amax) {
                amax = av;
            }
        }

        float dn;
        float inv;
        if (amax > 0.0f) {
            dn = amax / 127.0f;
            inv = 127.0f / amax;
        } else {
            dn = 0.0f;
            inv = 0.0f;
        }

        dst_blocks[bi].dn = dn;

        for (int i = 0; i < 128; ++i) {
            float x = std::isfinite(blk_src[i]) ? blk_src[i] * inv : 0.0f;
            int q = static_cast<int>(std::lrintf(x));
            q = std::clamp(q, -127, 127);
            dst_blocks[bi].qs[i] = static_cast<int8_t>(q);
        }
    }
}

inline void pf_unpack_hyper_i8s_host(const void* src, float* dst, int rows, int hch) noexcept {
    if (rows <= 0 || hch <= 0 || (hch & 127) != 0) {
        return;
    }

    const int num_blocks_per_row = hch >> 7;
    const int64_t total_blocks = static_cast<int64_t>(rows) * static_cast<int64_t>(num_blocks_per_row);
    const PfHyperI8sBlk128* src_blocks = reinterpret_cast<const PfHyperI8sBlk128*>(src);

    for (int64_t bi = 0; bi < total_blocks; ++bi) {
        const float dn = src_blocks[bi].dn;
        float* blk_dst = dst + bi * 128;

        for (int i = 0; i < 128; ++i) {
            blk_dst[i] = static_cast<float>(src_blocks[bi].qs[i]) * dn;
        }
    }
}

} // namespace vx::gpu
