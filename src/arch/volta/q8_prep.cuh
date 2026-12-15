#pragma once
// Included inside vx::kern::dense::p15. One thread keeps a pair of float4s
// live across the reduction. All non-Q8 and SXT calls keep their old path.
template<int NP, int THREADS>
__global__ void __launch_bounds__(THREADS, 4) vtq_q8_prep_kernel(
    const WindowHeader* hdr, int rows, int ldx, const float* __restrict__ x, int slot) {
  constexpr int NW = THREADS/32;
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n = active_rows(hdr, rows, 4 * NP);
  float4 a = {}, b = {};
  if (t < n) {
    const auto* px = reinterpret_cast<const float4*>(x + int64_t(t)*ldx);
    a = __ldg(px + tid);
    b = __ldg(px + tid + THREADS);
  }
  auto mx = [](float4 v) { return fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)), fmaxf(fabsf(v.z),fabsf(v.w))); };
  const float m = warp_max_pos_f32(fmaxf(mx(a),mx(b)));
  __shared__ float peaks[NW], inv;
  if (!lane) peaks[warp] = m;
  __syncthreads();
  if (!warp) {
    const float top = warp_max_pos_f32(lane < NW ? peaks[lane] : 0.f);
    if (!lane) {
      // frexpf for normal positives. Subnormals all hit the -110 clamp.
      int e = top > 0.f && isfinite(top) ? int(__float_as_uint(top) >> 23) - 126 : 0;
      e = max(-110, min(120,e));
      g_l1x_xscl[slot][t] = __uint_as_float(unsigned(127+e-14) << 23);
      inv = __uint_as_float(unsigned(127+14-e) << 23);
    }
  }
  __syncthreads();
  const float s = inv;
  auto put = [&](float4 v, int k) {
    const float x0=v.x*s, x1=v.y*s, x2=v.z*s, x3=v.w*s;
    const __half2 h0=__floats2half2_rn(x0,x1), h1=__floats2half2_rn(x2,x3);
    const float2 p=__half22float2(h0), q=__half22float2(h1);
    const __half2 l0=__floats2half2_rn(x0-p.x,x1-p.y), l1=__floats2half2_rn(x2-q.x,x3-q.y);
    const int offset = (k>>2)*(8*NP*16) + ((t>>2)*8+(t&3))*16 + (k&3)*4;
    __half* dst=g_l1x_xpack[slot]+offset;
    *reinterpret_cast<uint2*>(dst) = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),*reinterpret_cast<const uint32_t*>(&h1));
    *reinterpret_cast<uint2*>(dst+64) = make_uint2(*reinterpret_cast<const uint32_t*>(&l0),*reinterpret_cast<const uint32_t*>(&l1));
  };
  put(a,tid);
  put(b,tid+THREADS);
}

inline bool vtq_try_q8_prep(const GemvArgs& a, int R, int slot, cudaStream_t st) {
  static const bool on = [] {
    const char* v = std::getenv("VX_VTQ_PREP_ONCE");
    return (!v || !*v) ? true : (std::atoi(v) != 0);
  }();
  if (!on || R < 1 || R > 16 || a.ncols < 512 || a.ncols > 2048 || (a.ncols & (a.ncols - 1)) ||
      (a.ldx & 3) || (reinterpret_cast<uintptr_t>(a.x) & 15u)) return false;
  auto run = [&]<int NT>() {
    if (R <= 4) vtq_q8_prep_kernel<1,NT><<<4,NT,0,st>>>(a.hdr,R,a.ldx,a.x,slot);
    else if (R <= 8) vtq_q8_prep_kernel<2,NT><<<8,NT,0,st>>>(a.hdr,R,a.ldx,a.x,slot);
    else vtq_q8_prep_kernel<4,NT><<<16,NT,0,st>>>(a.hdr,R,a.ldx,a.x,slot);
  };
  if (a.ncols == 2048) run.template operator()<256>();
  else if (a.ncols == 1024) run.template operator()<128>();
  else run.template operator()<64>();
  return true;
}
