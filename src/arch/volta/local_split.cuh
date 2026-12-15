// Included by l1x_tc2_volta.cuh inside vx::kern::dense::p15.
// A CTA owns 8 output channels. Its four warps handle the same four
// K intervals as L1X. No other CTA writes those channels.
#pragma once
template <bool PACKED, int NP>
__global__ void __launch_bounds__(128, 3) local_split_q8_kernel(GemvArgs a, int slot) {
  const int n = active_rows(a.hdr, a.rows, 4 * NP);
  if (n <= 0) return;
  const int row0 = 8 * static_cast<int>(blockIdx.x);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, h = lane >> 4, rr = (lane & 3) + 4 * h;
  const int sr = (lane & 1) + 16 * h;
  const int count = a.ncols >> 9;
  const int start = warp * count;
  const __half* xp = g_l1x_xpack[slot] + rr * 16 + (qp & 1) * 8;
  const float* scale = g_l1x_xscl[slot];
  int sg, lo;
  seg_of(a, row0, sg, lo);
  const auto& g = a.seg[sg];
  const auto* w = g.w + static_cast<int64_t>(lo) * g.row_bytes;
  constexpr int WORDS = PACKED ? 40 : 35;
  __shared__ __align__(16) uint32_t tile[4][8 * WORDS];
  __shared__ float part[4][4 * NP][8];
  uint32_t* sm = tile[warp];
  uint4 q0{}, q1{};
  uint2 d{};
  uint32_t raw[9] = {};
  auto fetch = [&](int c) {
    if constexpr (PACKED) {
      const auto* p = w + (c >> 1) * 272;
      const auto* pq = p + (c & 1) * 128 + (lane >> 3) * g.row_bytes;
      q0 = wld(reinterpret_cast<const uint4*>(pq) + (lane & 7));
      q1 = wld(reinterpret_cast<const uint4*>(pq + 4 * g.row_bytes) + (lane & 7));
      if (lane < 8) d = wld(reinterpret_cast<const uint2*>(p + lane * g.row_bytes + 256 + (c & 1) * 8));
    } else {
      const auto* p = w + c * 136;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        raw[i] = wld(reinterpret_cast<const uint32_t*>(p + i * g.row_bytes) + lane);
      if (lane < 16)
        raw[8] = wld(reinterpret_cast<const uint32_t*>(p + (lane >> 1) * g.row_bytes) + 32 + (lane & 1));
    }
  };
  fetch(start);
  float acc[NP][8] = {};
#pragma unroll 1
  for (int step = 0; step < count; ++step) {
    __syncwarp();
    if constexpr (PACKED) {
      uint4* sm4 = reinterpret_cast<uint4*>(sm);
      sm4[(lane >> 3) * 10 + (lane & 7)] = q0;
      sm4[(4 + (lane >> 3)) * 10 + (lane & 7)] = q1;
      if (lane < 8) *reinterpret_cast<uint2*>(sm4 + lane * 10 + 8) = d;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) sm[i * WORDS + lane] = raw[i];
      if (lane < 16) sm[(lane >> 1) * WORDS + 32 + (lane & 1)] = raw[8];
    }
    __syncwarp();
    const int c = start + step;
    if (step + 1 < count) fetch(c + 1);
    const auto* line = sm + rr * WORDS;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint32_t l, r;
      float sc;
      int src;
      if constexpr (PACKED) {
        const uint32_t pair = line[32 + (b >> 1)];
        sc = f16f((b & 1) ? pair >> 16 : pair & 65535u);
        src = 4 * qp + sr;
        const uint2 v = *reinterpret_cast<const uint2*>(line + b * 8 + 2 * qp);
        l = v.x; r = v.y;
      } else {
        const auto* blk = line + (b >> 1) * 17;
        if ((b & 1) == 0) {
          sc = (qp == 0) ? f16f(blk[2 * qp] & 65535u) : 0.f;
          src = sr;
          l = __funnelshift_r(blk[2 * qp], blk[2 * qp + 1], 16);
          r = __funnelshift_r(blk[2 * qp + 1], blk[2 * qp + 2], 16);
        } else {
          sc = (qp == 3) ? f16f(blk[2 * qp + 2] >> 16) : 0.f;
          src = sr + 12;
          l = blk[9 + 2 * qp]; r = blk[10 + 2 * qp];
        }
      }
      l ^= 0x80808080u; r ^= 0x80808080u;
      const float s0 = __shfl_sync(0xffffffffu, sc, src);
      const float s1 = __shfl_sync(0xffffffffu, sc, src + 2);
      Tc2A8 A;
      tc2_prep_a8(A, tc2_code2(l, 0x4140u, 0x64806480u), tc2_code2(l, 0x4342u, 0x64806480u),
                  tc2_code2(r, 0x4140u, 0x64806480u), tc2_code2(r, 0x4342u, 0x64806480u));
      const int g16 = (c * 4 + b) * 2 + (qp >> 1);
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const uint4 x = __ldg(reinterpret_cast<const uint4*>(xp + (g16 * NP + p) * 128));
        Tc2Acc ca;
        tc2_mma_zero(ca);
        tc2_mma2_acc(ca, A, x.x, x.y, x.z, x.w);
        float v[8];
        tc2_mma_unpack(v, ca);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = fmaf(v[i], (i & 2) ? s1 : s0, acc[p][i]);
      }
    }
  }
#pragma unroll
  for (int p = 0; p < NP; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
    }
    if (qp == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = (lane & 1) + (i & 2) + 4 * h;
        const int t = 4 * p + (lane & 2) + (i & 1);
        part[warp][t][r] = __fmul_rn(acc[p][i] + acc[p][i + 4], __ldg(scale + t));
      }
    }
  }
  __syncthreads();
  const int t = threadIdx.x >> 3, r = threadIdx.x & 7;
  if (t < n) {
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) v += part[k][t][r];
    g.y[static_cast<int64_t>(t) * g.ldy + lo + r] = epilogue(g.epi, v);
  }
}
template <bool PACKED>
inline bool try_local_split(const GemvArgs& a, int np, int splits, int slot, cudaStream_t st) {
  static const int enabled = [] {
    const char* v = std::getenv("VX_VTQ_LOCAL_SPLIT");
    return (v && *v) ? std::atoi(v) : 3;
  }();
  if (!(enabled & (PACKED ? 1 : 2)) || splits != 4 || a.rows < 1 || a.rows > 4 * np ||
      a.ncols % 512 || a.ncols < 512 || (PACKED && np < 4 && a.ncols % 1024) ||
      a.total_rows <= 0 || (a.total_rows % 8)) return false;
  for (int i = 0; i < a.nseg; ++i)
    if ((a.seg[i].rows % 8) || (a.seg[i].row_bytes % (PACKED ? 16 : 4)) ||
        (reinterpret_cast<uintptr_t>(a.seg[i].w) & (PACKED ? 15u : 3u))) return false;
  const int grid = a.total_rows / 8;
  if (np == 4) local_split_q8_kernel<PACKED, 4><<<grid, 128, 0, st>>>(a, slot);
  else if (np == 2) local_split_q8_kernel<PACKED, 2><<<grid, 128, 0, st>>>(a, slot);
  else local_split_q8_kernel<PACKED, 1><<<grid, 128, 0, st>>>(a, slot);
  return true;
}
