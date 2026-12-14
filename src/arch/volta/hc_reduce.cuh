#pragma once
// H=2048 only. The down projection has already deposited all 16 partial
// sums in the per-stream workspace. This launch replaces its cross-CTA
// counter and prepares the packed up-projection input at the same time.
template<int NP>
__global__ void __launch_bounds__(256, 4) vtq_hc_reduce_pack_kernel(
    const WindowHeader* hdr, int row_off, int rc, int slot, float* __restrict__ t320_off) {
  constexpr int M = 256, rows = 4 * NP;
  const int t = int(blockIdx.x), r = int(threadIdx.x);
  const int lane = r & 31, warp = r >> 5;
  const int n = hdr ? max(0, min(rc, hdr->n_rows - row_off)) : rc;
  float f = 0.f;
  if (t < n) {
    const float* ws = g_q8s_ws[slot] + t * M + r;
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) sum += __ldg(ws + k * rows * M);
    const float z = sum * 0.25f;
    f = __fdividef(z, 1.f + __expf(-z));
    t320_off[t * M + r] = f;
  }
  __shared__ float maxima[8], inv;
  float m = warp_max_pos_f32(fabsf(f));
  if (!lane) maxima[warp] = m;
  __syncthreads();
  if (!warp) {
    m = warp_max_pos_f32(lane < 8 ? maxima[lane] : 0.f);
    if (!lane) {
      int e = m > 0.f && isfinite(m) ? int(__float_as_uint(m) >> 23) - 126 : 0;
      e = max(-110, min(120, e));
      g_q8s_t320_scl[slot][t] = __uint_as_float(unsigned(127 + e - 14) << 23);
      inv = __uint_as_float(unsigned(127 + 14 - e) << 23);
    }
  }
  __syncthreads();
  const float y = f * inv;
  const __half hi = __float2half_rn(y);
  const __half lo = __float2half_rn(y - __half2float(hi));
  const int idx = (r >> 3) * (8 * NP * 8) + ((t >> 2) * 8 + (t & 3)) * 8 + (r & 7);
  __half* dst = g_q8s_t320_pack[slot];
  dst[idx] = hi;
  dst[idx + 32] = lo;
}

inline bool vtq_hc_reduce_on(int np) {
  static const int flag = [] {
    const char* s = std::getenv("VX_VTQ_HC_REDUCE");
    return (s && *s) ? std::atoi(s) : 4;
  }();
  return (flag & np) != 0;
}

template<int NP>
inline void vtq_hc_reduce_launch(const WindowHeader* hdr, int row_off, int rc, int slot, float eps,
      const uint8_t* wdn, const uint8_t* wup, const uint8_t* winj, int inj_type, int64_t inj_rb,
      const float* hyp, float* t, float* inj, float* mixed, bool ffn, bool clear, bool inject, cudaStream_t st) {
  constexpr int W = NP == 1 ? 4 : 8;
  constexpr int sm_down = (8 * NP) * (NP == 4 ? 136 : 520) * sizeof(__half);
  constexpr int sm_up = W * 8 * 4 * NP * sizeof(float);
  const int nblocks = 128 + (inject ? 16 : 0);
  if constexpr (NP == 4) {
    hc_down_q8s_r16_kernel<2048,true><<<nblocks,128,sm_down,st>>>(
        hdr,row_off,rc,slot,eps,wdn,winj,inj_type,inj_rb,hyp,t,inj,ffn,clear);
  } else {
    hc_down_q8s_tc_kernel<NP,16,2048,true><<<nblocks,128,sm_down,st>>>(
        hdr,row_off,rc,slot,eps,wdn,winj,inj_type,inj_rb,hyp,t,inj,ffn,clear);
  }
  vtq_hc_reduce_pack_kernel<NP><<<4*NP,256,0,st>>>(hdr,row_off,rc,slot,t);
  hc_up_q8s_tc_kernel<NP,W,true,2048><<<2048/(2*W),32*W,sm_up,st>>>(
      hdr,row_off,rc,slot,eps,wup,t,hyp,mixed,ffn);
}
