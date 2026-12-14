#pragma once
// Optional T5 expert projection. Reads the same 656-byte tile as vtq_kernels.cuh.
#include "kern/vtq_kernels.cuh"
namespace vx::kern::vtq_k {
inline int direct_mode(bool down) {
  static const int gu = [] { const char* v = std::getenv("VX_VTQ_DIRECT_GU"); return (v && *v) ? std::atoi(v) : 2; }();
  static const int dn = [] { const char* v = std::getenv("VX_VTQ_DIRECT_DN"); return (v && *v) ? std::atoi(v) : 2; }();
  const int m = down ? dn : gu;
  return m == 1 || m == 2 ? m : 0;
}

__device__ __forceinline__ uint32_t direct_lookup(uint32_t book, uint32_t sel, uint32_t i0, uint32_t i1,
                                                   uint32_t i2, uint32_t i3) {
  const uint32_t v0 = __shfl_sync(0xffffffffu, book, i0);
  const uint32_t v1 = __shfl_sync(0xffffffffu, book, i1);
  const uint32_t v2 = __shfl_sync(0xffffffffu, book, i2);
  const uint32_t v3 = __shfl_sync(0xffffffffu, book, i3);
  return __byte_perm(__byte_perm(v0, v1, sel), __byte_perm(v2, v3, sel), 0x5410u);
}

// Every lane holds one entry of the complete T5 codebook. The low bit of
// symbol 7 is the parity of bits 1,6,11,16,21,26,31 after sign normalization.
__device__ __forceinline__ void direct_t5(const uint8_t* tile, int lane, uint32_t book, float& scale, uint32_t (&d)[8]) {
  using namespace vx::quant::vtq;
  scale = f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile) + lane_row(lane)));
  const uint4 v = vtq_ld128<true>(reinterpret_cast<const uint4*>(tile + 16) + lane);
  const uint32_t high = vtq_ld32<true>(reinterpret_cast<const uint32_t*>(tile + 528) + lane);
  const uint32_t words[4] = {v.x, v.y, v.z, v.w};
  uint32_t sel = 0x40;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t r = words[i], inv = 0u - (r & 1u);
    const uint32_t lo = r ^ inv, hi = (high >> (8 * i)) ^ inv;
    const uint32_t last = ((hi >> 3) & 30u) | (__popc(lo & 0x84210842u) & 1u);
    const uint32_t a = direct_lookup(book, sel, (lo >> 1) & 31, (lo >> 6) & 31, (lo >> 11) & 31, (lo >> 16) & 31);
    const uint32_t b = direct_lookup(book, sel, (lo >> 21) & 31, (lo >> 26) & 31, ((lo >> 31) | (hi << 1)) & 31, last);
    d[2*i] = (a ^ inv) + (0x01010101u & inv);
    d[2*i+1] = (b ^ inv) + (0x01010101u & inv);
    sel = 0x40 + (((r >> 1) & 1u) | ((r >> 5) & 2u)) * 0x11;
  }
}

__device__ __forceinline__ int direct_dot(const uint32_t (&mw)[8], const VtqAct128* x, int q) {
  const int4 a = __ldg(reinterpret_cast<const int4*>(x->qs[q]));
  const int4 b = __ldg(reinterpret_cast<const int4*>(x->qs[q]) + 1);
  int u = dp4a_u8s8(mw[0], a.x, 0), v = dp4a_u8s8(mw[4], b.x, 0);
  u = dp4a_u8s8(mw[1], a.y, u); v = dp4a_u8s8(mw[5], b.y, v);
  u = dp4a_u8s8(mw[2], a.z, u); v = dp4a_u8s8(mw[6], b.z, v);
  u = dp4a_u8s8(mw[3], a.w, u); v = dp4a_u8s8(mw[7], b.w, v);
  int sum = u + v - 128 * static_cast<int>(__ldg(&x->sum_q[q]));
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  sum += __shfl_xor_sync(0xffffffffu, sum, 8);
  return sum;
}

// Each block owns 32 contiguous output channels for one group at a time.
// No scan over unrelated groups and no shared activation copy. Groups with
// more than eight entries are processed in the same chunks as the original.
template<bool Down, bool Register>
__global__ void __launch_bounds__(128, 4) vtq_direct_kernel(
    const unsigned long long* __restrict__ ptr, const int* __restrict__ starts, const int* __restrict__ count,
    const int* __restrict__ index, const VtqAct128* __restrict__ x, int64_t offset, float* __restrict__ y,
    float* __restrict__ up) {
  using namespace vx::quant::vtq;
  constexpr int NB = Down ? 4 : 16, M = Down ? 2048 : 512, TB = Traits<kVTQ_T5>::kTileBytes;
  const int ng = *count;
  if (static_cast<int>(blockIdx.y) >= ng) return;
  const int lane = threadIdx.x & 31, q = lane_quadpair(lane), j = lane_row(lane);
  const int tile = blockIdx.x * 4 + (threadIdx.x >> 5);
  const bool is_up = !Down && tile >= M / 8;
  const int row = tile * 8 - (is_up ? M : 0);
  const int64_t offs = (Down || is_up ? offset : 0) + int64_t(row / 8) * NB * TB;
  float* out = (is_up ? up : y) + row;
  __shared__ VtqSmemLut<kVTQ_T5> shared_table;
  uint32_t book = 0;
  if constexpr (Register) {
    book = kVtqPkEvenB5[lane];
  } else {
    init_vtq_smem_lut<kVTQ_T5>(shared_table, threadIdx.x, 128);
    __syncthreads();
  }
  const int ra = (lane & 1) + 4 * (lane >> 4);
  const int ca = 4 * q + (lane & 2);
  for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
    const uint8_t* w = reinterpret_cast<const uint8_t*>(ptr[g]) + offs;
    const int end = starts[g + 1];
    for (int ec = starts[g]; ec < end; ec += 8) {
      const int nc = min(end - ec, 8);
      if (nc <= 2) {
        const int i0 = Down ? ec : index[ec];
        const int i1 = nc == 2 ? (Down ? ec + 1 : index[ec + 1]) : i0;
        float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
          float d; uint32_t mw[8];
          if constexpr (Register) direct_t5(w + b * TB, lane, book, d, mw);
          else vtq_load_decode_lane_qp_lut<kVTQ_T5, true>(w + b * TB, lane, shared_table, d, mw);
          const VtqAct128* a0 = x + i0 * NB + b;
          const int diff0 = direct_dot(mw, a0, q);
          const float s0 = __ldg(&a0->scale);
          acc0 += float(diff0) * (Down ? 0.5f * d * s0 : d * (0.5f * s0));
          if (nc == 2) {
            const VtqAct128* a1 = x + i1 * NB + b;
            const int diff1 = direct_dot(mw, a1, q);
            const float s1 = __ldg(&a1->scale);
            acc1 += float(diff1) * (Down ? 0.5f * d * s1 : d * (0.5f * s1));
          }
        }
        if (q == 0) {
          out[(Down ? index[ec] : ec) * M + j] = acc0;
          if (nc == 2) out[(Down ? index[ec + 1] : ec + 1) * M + j] = acc1;
        }
      } else {
        const int src = ec + (j < nc ? j : 0);
        const int id = Down ? src : index[src];
        float acc[8] = {};
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
          const VtqAct128* ax = x + id * NB + b;
          const int4 p = __ldg(reinterpret_cast<const int4*>(ax->qs[q]));
          const int4 t = __ldg(reinterpret_cast<const int4*>(ax->qs[q]) + 1);
          const int32_t packed[8] = {p.x,p.y,p.z,p.w,t.x,t.y,t.z,t.w};
          const float sx = __ldg(&ax->scale);
          float d; uint32_t mw[8];
          if constexpr (Register) direct_t5(w + b * TB, lane, book, d, mw);
          else vtq_load_decode_lane_qp_lut<kVTQ_T5, true>(w + b * TB, lane, shared_table, d, mw);
          float sub[8] = {};
#pragma unroll
          for (int z = 0; z < 8; ++z) {
            uint32_t a0, a1, b0, b1;
            bytes4_to_half2x2_0x6000(mw[z], a0, a1);
            s8x4_to_half2x2(packed[z], b0, b1);
            vtq_mma_m8n8k4(sub, a0, a1, b0, b1);
          }
          const int rr = 4 * q + (lane & 1) + (lane & 16);
          const float sa = __shfl_sync(0xffffffffu, d, rr);
          const float sb = __shfl_sync(0xffffffffu, d, rr + 2);
#pragma unroll
          for (int z = 0; z < 4; ++z) {
            const int i = (z & 1) + 2 * (z & 2);
            const float scale = __shfl_sync(0xffffffffu, sx, ca + (z & 1) + 8 * (z & 2));
            acc[i] = fmaf(sa * scale, sub[i], acc[i]);
            acc[i+2] = fmaf(sb * scale, sub[i+2], acc[i+2]);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
          acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
          const int c = (lane & 2) + (i & 1) + (i & 4);
          if (q == 0 && c < nc) out[(Down ? index[ec + c] : ec + c) * M + ra + (i & 2)] = acc[i];
        }
      }
    }
  }
}

template<bool Down>
inline void launch_direct(int mode, int cells, cudaStream_t s, const unsigned long long* ptr, const int* starts,
                          const int* count, const int* index, const VtqAct128* x, int64_t offset,
                          float* out, float* up) {
  const dim3 grid(Down ? 64 : 32, std::clamp(cells, 1, 48));
  if (mode == 1)
    vtq_direct_kernel<Down, false><<<grid,128,0,s>>>(ptr,starts,count,index,x,offset,out,up);
  else
    vtq_direct_kernel<Down, true><<<grid,128,0,s>>>(ptr,starts,count,index,x,offset,out,up);
}
} // namespace vx::kern::vtq_k
