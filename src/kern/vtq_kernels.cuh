#pragma once
// Volta sm_70 Native VTQ 1.0 Kernels (GGUF types 64..69: VTQ_T2 .. VTQ_T5).
//
// Engineered specifically for NVIDIA Volta (sm_70):
//   1. Half-Warp Dual-Block R_64 = (1/8) * H_64 * D(s_64) in-register rotation (4 shuffles, 2 blocks/warp)
//      packing directly into 144-byte Quadpair-ordered VtqAct128 (reusing hc3::Scratch::xq / hq with 0 extra VRAM!).
//   2. Pre-Swizzled [M=8 x K=128] Volta Quadpair Super-Tile execution (ZERO weight SMEM, ZERO __syncwarp, ZERO IMUL):
//      - nc == 1 fast path: 1 warp decodes 8 rows simultaneously in registers and executes 8x dp4a + 2x xor-shuffles!
//      - nc == 2..8 Tensor Core path: 1 warp feeds 0x6000 exact zero-residual half2 A-fragments and 0x6480 zero-centered
//        half2 B-fragments directly into Volta `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` (125 TFLOPS HMMA!),
//        computing 8 rows x up to 8 tokens in a SINGLE weight load pass!
//   3. 1-Wave 32-rows/CTA (64 CTAs for H=2048 <= 80 SMs) SMEM-cached down kernel eliminating Wave-2 tail stalls.
//   4. Batch-invariant dense GEMV & Exact FP32 dense2 routed-expert fallback kernels (supporting both canonical & QP).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "exec/window.h"
#include "kern/deq.cuh"
#include "kern/gemv.cuh"
#include "quant/vtq.h"

namespace vx::kern::vtq_k {

// 128-element (2 x R_64) Quadpair-ordered activation block: 144 B == 4 * sizeof(hc3::block_q8_1) == sizeof(FitqAct128).
struct alignas(16) VtqAct128 {
  float scale;
  int16_t sum_q[4];
  uint32_t pad;
  int32_t qs[4][8];  // qs[q][2*st + h] matches lane slice q in 0..3, step st in 0..3!
};
static_assert(sizeof(VtqAct128) == 144, "VtqAct128 must be 144 bytes");

__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t a_u8, int32_t b_s8, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(static_cast<uint32_t>(b_s8)), "r"(c));
  return d;
#else
  int32_t acc = c;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>((a_u8 >> (8 * k)) & 0xFFu);
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b_s8) >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

__device__ __forceinline__ int32_t pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

// Convert packed s8x4 -> two zero-centered half2 words (-127.0 .. +127.0) via 0x6400 - 1152.0 (0x6480):
__device__ __forceinline__ void s8x4_to_half2x2(int32_t s8x4, uint32_t& b01, uint32_t& b23) {
  const uint32_t u = static_cast<uint32_t>(s8x4) ^ 0x80808080u;
  constexpr uint32_t kExp6400 = 0x64006400u;
  constexpr uint32_t kBias1152 = 0x64806480u;
  const uint32_t r01 = __byte_perm(u, kExp6400, 0x5150u);
  const uint32_t r23 = __byte_perm(u, kExp6400, 0x5352u);
  const __half2 bias = *reinterpret_cast<const __half2*>(&kBias1152);
  *reinterpret_cast<__half2*>(&b01) = __hsub2(*reinterpret_cast<const __half2*>(&r01), bias);
  *reinterpret_cast<__half2*>(&b23) = __hsub2(*reinterpret_cast<const __half2*>(&r23), bias);
}

// Native Volta sm_70 mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 (with portable fallback on sm_75+):
__device__ __forceinline__ void vtq_mma_m8n8k4(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3;
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
  const int src_r0 = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int src_r1 = 4 * q + (rDb & 3) + 16 * (rDb >> 2);
  const uint32_t ar0_0 = __shfl_sync(0xffffffffu, a0, src_r0);
  const uint32_t ar0_1 = __shfl_sync(0xffffffffu, a1, src_r0);
  const uint32_t ar1_0 = __shfl_sync(0xffffffffu, a0, src_r1);
  const uint32_t ar1_1 = __shfl_sync(0xffffffffu, a1, src_r1);
  const float2 fa0_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_0));
  const float2 fa0_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_1));
  const float2 fa1_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_0));
  const float2 fa1_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_1));
#pragma unroll
  for (int ci = 0; ci < 4; ++ci) {
    const int cD = (lane & 2) + (ci & 1) + 4 * (ci >> 1);
    const int src_c = 4 * q + (cD & 3) + 16 * (cD >> 2);
    const uint32_t bc0 = __shfl_sync(0xffffffffu, b0, src_c);
    const uint32_t bc1 = __shfl_sync(0xffffffffu, b1, src_c);
    const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bc0));
    const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bc1));
    const int idx0 = (ci & 1) + ((ci & 2) << 1);
    const int idx1 = idx0 + 2;
    d[idx0] += fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
    d[idx1] += fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
  }
#endif
}

// Quantize one warp's 128 floats -> Quadpair-ordered VtqAct128 (Half-warp dual R_64 in registers, ZERO SMEM!)
__device__ __forceinline__ void quant_vtq_act128_in_reg(
    float v0, float v1, float v2, float v3, int lane, VtqAct128* dst) {
  quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
  const float scale = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv_s = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
  const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
  const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
  const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
  const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));

  const int q_dst = (lane >> 2) & 3;
  const int w_dst = ((lane >> 4) << 2) | (lane & 3);
  dst->qs[q_dst][w_dst] = pack_s8x4(q0, q1, q2, q3);

  int32_t s_slice = q0 + q1 + q2 + q3;
  s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 1);
  s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 2);
  s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 16);
  if ((lane & 19) == 0) {
    dst->sum_q[q_dst] = static_cast<int16_t>(s_slice);
  }
  if (lane == 0) {
    dst->scale = scale;
    dst->pad = 0u;
  }
}

// ============================================================================================================
// 1. Batch-Invariant Dense GEMV Kernels (Canonical GGUF layout, Exact rotated FP32)
// ============================================================================================================

template <int VTYPE, int T, class EP>
__global__ void __launch_bounds__(256, 2)
vtq_gemv2_f32_kernel(const GemvArgs a, const EP ep) {
  constexpr int BB = quant::vtq::Traits<VTYPE>::kBlockBytes;

  __shared__ float sm_x[T][4][128];
  __shared__ uint8_t sm_w[8][4 * BB + 16];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 2;  // 0..7 (we use 0..3 -> 16 active lanes decode 4 blocks x 4 slices!)
  const int q_sl = lane & 3;

  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < a.total_rows;
  int s = 0, lo = 0;
  if (valid) {
    int rem_o = o;
    while (s + 1 < a.nseg && rem_o >= a.seg[s].rows) rem_o -= a.seg[s++].rows;
    lo = rem_o;
  }
  const int n_act = active_rows(a.hdr, a.rows, T);
  const int nb = a.ncols >> 7;
  const uint8_t* wrow = valid ? (a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes) : a.seg[0].w;

  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    const int n_jobs = T * rem;
    for (int job = warp; job < n_jobs; job += 8) {
      const int tok = job / rem;
      const int bj = job - tok * rem;
      const int gtok = tok < n_act ? tok : 0;
      const float4 xv = __ldg(reinterpret_cast<const float4*>(
          a.x + static_cast<int64_t>(gtok) * a.ldx + static_cast<int64_t>(b0 + bj) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[tok][bj])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const int nbytes = rem * BB;
    const uint8_t* gsrc = wrow + static_cast<int64_t>(b0) * BB;
    for (int i = lane * 2; i < nbytes; i += 64) {
      *reinterpret_cast<uint16_t*>(sm_w[warp] + i) = __ldg(reinterpret_cast<const uint16_t*>(gsrc + i));
    }
    __syncwarp();

    float bsum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) bsum[t] = 0.0f;

    if (bi < rem) {
      const uint8_t* blk = sm_w[warp] + bi * BB;
      const float d = quant::vtq::f16_to_f32(quant::vtq::rd_u16_le(blk));
      uint32_t mw[8];
      quant::vtq::decode_slice_canonical<VTYPE>(blk + 2, q_sl, mw);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const int col = (st < 2) ? (16 * q_sl + 8 * st) : (64 + 16 * q_sl + 8 * (st - 2));
        float flo[4], fhi[4];
        quant::vtq::bytes4_to_f32x4(mw[2 * st], flo);
        quant::vtq::bytes4_to_f32x4(mw[2 * st + 1], fhi);
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const float4 x0 = *reinterpret_cast<const float4*>(&sm_x[t][bi][col]);
          const float4 x1 = *reinterpret_cast<const float4*>(&sm_x[t][bi][col + 4]);
          float p = bsum[t];
          p = fmaf(flo[0], x0.x, p); p = fmaf(flo[1], x0.y, p); p = fmaf(flo[2], x0.z, p); p = fmaf(flo[3], x0.w, p);
          p = fmaf(fhi[0], x1.x, p); p = fmaf(fhi[1], x1.y, p); p = fmaf(fhi[2], x1.z, p); p = fmaf(fhi[3], x1.w, p);
          bsum[t] = p;
        }
      }
#pragma unroll
      for (int t = 0; t < T; ++t) bsum[t] *= d;
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
      float v = bsum[t];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      acc[t] += v;
    }
    __syncthreads();
  }

  if (valid && lane == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n_act) ep.store(a, s, lo, t, acc[t]);
    }
  }
}

template <int VTYPE, class EP>
inline void launch_vtq_gemv2(const GemvArgs& a, int T, cudaStream_t st, const EP& ep) {
  if (a.total_rows <= 0) return;
  const unsigned blocks = static_cast<unsigned>((a.total_rows + 7) / 8);
  switch (T) {
    case 1: vtq_gemv2_f32_kernel<VTYPE, 1, EP><<<blocks, 256, 0, st>>>(a, ep); break;
    case 2: vtq_gemv2_f32_kernel<VTYPE, 2, EP><<<blocks, 256, 0, st>>>(a, ep); break;
    case 3: vtq_gemv2_f32_kernel<VTYPE, 3, EP><<<blocks, 256, 0, st>>>(a, ep); break;
    case 4: vtq_gemv2_f32_kernel<VTYPE, 4, EP><<<blocks, 256, 0, st>>>(a, ep); break;
    default: vtq_gemv2_f32_kernel<VTYPE, 8, EP><<<blocks, 256, 0, st>>>(a, ep); break;
  }
}

// ============================================================================================================
// 2. Dense2 Exact Rotated FP32 Routed-Expert Kernels (Canonical & Pre-Swizzled Quadpair QP layouts)
// ============================================================================================================

template <int VTYPE>
__global__ void __launch_bounds__(256, 3)
vtq_expert_gate_up2_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                           const float* x, Dims d, float* hbuf) {
  constexpr int BB = quant::vtq::Traits<VTYPE>::kBlockBytes;
  __shared__ float sm_x[4][128];
  __shared__ uint8_t sm_w[8][4 * BB + 16];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int bi = lane >> 2, q_sl = lane & 3;
  const int j = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = j < d.ff;
  const int jc = valid ? j : (d.ff - 1);

  const int64_t row_bytes = slab_bytes / d.ff;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* wr[2] = {base + static_cast<int64_t>(jc) * row_bytes,
                          base + slab_bytes + static_cast<int64_t>(jc) * row_bytes};
  const float* xr = x + static_cast<int64_t>(r) * d.H;
  const int nb = d.H >> 7;

  float acc[2] = {0.0f, 0.0f};
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int nbytes = rem * BB;
      const uint8_t* gsrc = wr[m] + static_cast<int64_t>(b0) * BB;
      for (int i = lane * 2; i < nbytes; i += 64)
        *reinterpret_cast<uint16_t*>(sm_w[warp] + i) = __ldg(reinterpret_cast<const uint16_t*>(gsrc + i));
      __syncwarp();

      float p = 0.0f;
      if (bi < rem) {
        const uint8_t* blk = sm_w[warp] + bi * BB;
        const float sc = quant::vtq::f16_to_f32(quant::vtq::rd_u16_le(blk));
        uint32_t mw[8];
        quant::vtq::decode_slice_canonical<VTYPE>(blk + 2, q_sl, mw);
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const int col = (st < 2) ? (16 * q_sl + 8 * st) : (64 + 16 * q_sl + 8 * (st - 2));
          float flo[4], fhi[4];
          quant::vtq::bytes4_to_f32x4(mw[2 * st], flo);
          quant::vtq::bytes4_to_f32x4(mw[2 * st + 1], fhi);
          const float4 x0 = *reinterpret_cast<const float4*>(&sm_x[bi][col]);
          const float4 x1 = *reinterpret_cast<const float4*>(&sm_x[bi][col + 4]);
          p = fmaf(flo[0], x0.x, p); p = fmaf(flo[1], x0.y, p); p = fmaf(flo[2], x0.z, p); p = fmaf(flo[3], x0.w, p);
          p = fmaf(fhi[0], x1.x, p); p = fmaf(fhi[1], x1.y, p); p = fmaf(fhi[2], x1.z, p); p = fmaf(fhi[3], x1.w, p);
        }
        p *= sc;
      }
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
      acc[m] += p;
      __syncwarp();
    }
    __syncthreads();
  }
  if (valid && lane == 0) hbuf[static_cast<int64_t>(cell) * d.ff + j] = silu_f(acc[0]) * acc[1];
}

template <int VTYPE>
__global__ void __launch_bounds__(256, 3)
vtq_expert_down2_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                        int64_t down_row, const float* h, Dims d, float* out) {
  constexpr int BB = quant::vtq::Traits<VTYPE>::kBlockBytes;
  __shared__ float sm_h[4][128];
  __shared__ uint8_t sm_w[8][4 * BB + 16];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int bi = lane >> 2, q_sl = lane & 3;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < d.H;
  const int oc = valid ? o : (d.H - 1);

  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab + static_cast<int64_t>(oc) * down_row;
  const float* hr = h + static_cast<int64_t>(cell) * d.ff;
  const int nb = d.ff >> 7;

  float acc = 0.0f;
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = hv.x, v1 = hv.y, v2 = hv.z, v3 = hv.w;
      quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_h[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const int nbytes = rem * BB;
    const uint8_t* gsrc = wrow + static_cast<int64_t>(b0) * BB;
    for (int i = lane * 2; i < nbytes; i += 64)
      *reinterpret_cast<uint16_t*>(sm_w[warp] + i) = __ldg(reinterpret_cast<const uint16_t*>(gsrc + i));
    __syncwarp();

    float p = 0.0f;
    if (bi < rem) {
      const uint8_t* blk = sm_w[warp] + bi * BB;
      const float sc = quant::vtq::f16_to_f32(quant::vtq::rd_u16_le(blk));
      uint32_t mw[8];
      quant::vtq::decode_slice_canonical<VTYPE>(blk + 2, q_sl, mw);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const int col = (st < 2) ? (16 * q_sl + 8 * st) : (64 + 16 * q_sl + 8 * (st - 2));
        float flo[4], fhi[4];
        quant::vtq::bytes4_to_f32x4(mw[2 * st], flo);
        quant::vtq::bytes4_to_f32x4(mw[2 * st + 1], fhi);
        const float4 x0 = *reinterpret_cast<const float4*>(&sm_h[bi][col]);
        const float4 x1 = *reinterpret_cast<const float4*>(&sm_h[bi][col + 4]);
        p = fmaf(flo[0], x0.x, p); p = fmaf(flo[1], x0.y, p); p = fmaf(flo[2], x0.z, p); p = fmaf(flo[3], x0.w, p);
        p = fmaf(fhi[0], x1.x, p); p = fmaf(fhi[1], x1.y, p); p = fmaf(fhi[2], x1.z, p); p = fmaf(fhi[3], x1.w, p);
      }
      p *= sc;
    }
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    acc += p;
    __syncthreads();
  }
  if (valid && lane == 0) out[static_cast<int64_t>(cell) * d.H + o] = acc;
}

// Pre-Swizzled Quadpair (QP) Exact FP32 Routed-Expert Kernels (1 warp = 8 rows simultaneously, 0 weight SMEM!)
template <int VTYPE>
__global__ void __launch_bounds__(128, 4)
vtq_expert_gate_up2_qp_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                              const float* x, Dims d, float* hbuf) {
  constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
  __shared__ float sm_x[128];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q = quant::vtq::lane_quadpair(lane);
  const int j = quant::vtq::lane_row(lane);
  const int mt = static_cast<int>(blockIdx.x) * 4 + warp;  // 4 warps x 8 rows = 32 rows/CTA
  const int row_out = mt * 8 + j;
  const bool valid_tile = (mt * 8 + 7) < d.ff;
  const int mt_c = (mt * 8 < d.ff) ? mt : 0;

  const int nb = d.H >> 7;
  const int64_t tile_row_b = static_cast<int64_t>(nb) * TB;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* tr[2] = {base + static_cast<int64_t>(mt_c) * tile_row_b,
                          base + slab_bytes + static_cast<int64_t>(mt_c) * tile_row_b};
  const float* xr = x + static_cast<int64_t>(r) * d.H;

  float acc[2] = {0.0f, 0.0f};
  for (int b = 0; b < nb; ++b) {
    if (warp == 0) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + static_cast<int64_t>(b) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x)[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    if (valid_tile) {
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        float sc;
        uint32_t mw[8];
        quant::vtq::vtq_load_decode_lane_qp<VTYPE, true>(tr[m] + static_cast<int64_t>(b) * TB, lane, sc, mw);
        float p = 0.0f;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
          float flo[4], fhi[4];
          quant::vtq::bytes4_to_f32x4(mw[2 * st], flo);
          quant::vtq::bytes4_to_f32x4(mw[2 * st + 1], fhi);
          const float4 x0 = *reinterpret_cast<const float4*>(&sm_x[col]);
          const float4 x1 = *reinterpret_cast<const float4*>(&sm_x[col + 4]);
          p = fmaf(flo[0], x0.x, p); p = fmaf(flo[1], x0.y, p); p = fmaf(flo[2], x0.z, p); p = fmaf(flo[3], x0.w, p);
          p = fmaf(fhi[0], x1.x, p); p = fmaf(fhi[1], x1.y, p); p = fmaf(fhi[2], x1.z, p); p = fmaf(fhi[3], x1.w, p);
        }
        p *= sc;
        p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
        p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
        acc[m] += p;
      }
    }
    __syncthreads();
  }
  if (valid_tile && q == 0 && row_out < d.ff) {
    hbuf[static_cast<int64_t>(cell) * d.ff + row_out] = silu_f(acc[0]) * acc[1];
  }
}

template <int VTYPE>
__global__ void __launch_bounds__(128, 4)
vtq_expert_down2_qp_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                           const float* h, Dims d, float* out) {
  constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
  __shared__ float sm_h[128];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q = quant::vtq::lane_quadpair(lane);
  const int j = quant::vtq::lane_row(lane);
  const int mt = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row_out = mt * 8 + j;
  const bool valid_tile = (mt * 8 + 7) < d.H;
  const int mt_c = (mt * 8 < d.H) ? mt : 0;

  const int nb = d.ff >> 7;
  const int64_t tile_row_b = static_cast<int64_t>(nb) * TB;
  const uint8_t* trow = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab + static_cast<int64_t>(mt_c) * tile_row_b;
  const float* hr = h + static_cast<int64_t>(cell) * d.ff;

  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) {
    if (warp == 0) {
      const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + static_cast<int64_t>(b) * 128 + lane * 4));
      float v0 = hv.x, v1 = hv.y, v2 = hv.z, v3 = hv.w;
      quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_h)[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    if (valid_tile) {
      float sc;
      uint32_t mw[8];
      quant::vtq::vtq_load_decode_lane_qp<VTYPE, true>(trow + static_cast<int64_t>(b) * TB, lane, sc, mw);
      float p = 0.0f;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
        float flo[4], fhi[4];
        quant::vtq::bytes4_to_f32x4(mw[2 * st], flo);
        quant::vtq::bytes4_to_f32x4(mw[2 * st + 1], fhi);
        const float4 x0 = *reinterpret_cast<const float4*>(&sm_h[col]);
        const float4 x1 = *reinterpret_cast<const float4*>(&sm_h[col + 4]);
        p = fmaf(flo[0], x0.x, p); p = fmaf(flo[1], x0.y, p); p = fmaf(flo[2], x0.z, p); p = fmaf(flo[3], x0.w, p);
        p = fmaf(fhi[0], x1.x, p); p = fmaf(fhi[1], x1.y, p); p = fmaf(fhi[2], x1.z, p); p = fmaf(fhi[3], x1.w, p);
      }
      p *= sc;
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
      acc += p;
    }
    __syncthreads();
  }
  if (valid_tile && q == 0 && row_out < d.H) {
    out[static_cast<int64_t>(cell) * d.H + row_out] = acc;
  }
}

// ============================================================================================================
// 3. HC3 Volta Native Routed-Expert Kernels:
//    - Activation prep: vtq_hc3_quant_x_kernel / vtq_hc3_swiglu_entries_kernel / vtq_hc3_hbuf_entries_kernel
//    - Pre-Swizzled Quadpair (QP) Kernels (GRP_NC_MAX = 8!):
//        * nc == 1: 8-row simultaneous coalesced dp4a + 2 xor-shuffles (ZERO 0x6000 unpack overhead!)
//        * nc >= 2: Volta HMMA mma.sync.aligned.m8n8k4 (125 TFLOPS, 8 rows x up to 8 tokens in 1 weight pass!)
// ============================================================================================================

[[maybe_unused]] static __global__ void __launch_bounds__(256)
vtq_hc3_quant_x_kernel(const exec::WindowHeader* hdr, const float* x, int H, int max_rows, VtqAct128* dst) {
  const int n_rows = min(hdr->n_rows, max_rows);
  const int nb = H >> 7;
  const int idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (idx >= n_rows * nb) return;
  const int r = idx / nb;
  const int b = idx - r * nb;
  const int lane = threadIdx.x & 31;
  const float4 xv = __ldg(reinterpret_cast<const float4*>(
      x + static_cast<int64_t>(r) * H + static_cast<int64_t>(b) * 128 + lane * 4));
  quant_vtq_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, dst + idx);
}

[[maybe_unused]] static __global__ void __launch_bounds__(256)
vtq_hc3_swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              const int* __restrict__ grp_start, const int* __restrict__ n_groups_ptr,
                              int n_ff, VtqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int nb = n_ff >> 7;
  const int idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (idx >= total_entries * nb) return;
  const int e = idx / nb;
  const int b = idx - e * nb;
  const int lane = threadIdx.x & 31;
  const int off = b * 128 + lane * 4;
  const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + static_cast<int64_t>(e) * n_ff + off));
  const float4 uv = __ldg(reinterpret_cast<const float4*>(up + static_cast<int64_t>(e) * n_ff + off));
  quant_vtq_act128_in_reg(silu_f(gv.x) * uv.x, silu_f(gv.y) * uv.y, silu_f(gv.z) * uv.z, silu_f(gv.w) * uv.w, lane,
                          hq + idx);
}

[[maybe_unused]] static __global__ void __launch_bounds__(256)
vtq_hc3_hbuf_entries_kernel(const float* __restrict__ hbuf, const int* __restrict__ grp_start,
                            const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                            int n_ff, VtqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int e = static_cast<int>(blockIdx.x);
  if (e >= total_entries) return;
  const int nb = n_ff >> 7;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int cell = ent_dst[e];
  const float* hr = hbuf + static_cast<int64_t>(cell) * n_ff;
  VtqAct128* dst = hq + static_cast<int64_t>(e) * nb;
  for (int b = warp; b < nb; b += 8) {
    const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + b * 128 + lane * 4));
    quant_vtq_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, dst + b);
  }
}

// Dedicated Low-Row (rows <= 2, Raw R=1..2) Split-K=4 + Fused Gate&Up (2x Act Reuse) Kernel (STACK:0, LDC:0):
template <int VTYPE>
__global__ void __launch_bounds__(256, 3)
vtq_hc3_gulop_sk4_r1_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                            const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                            const VtqAct128* __restrict__ xq, int64_t up_off,
                            int n_ff, int n_embd, float* __restrict__ gate_out, float* __restrict__ up_out) {
  constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
  __shared__ quant::vtq::VtqSmemLut<VTYPE> sm_lut;
  __shared__ float sm_red_g[2][2][3][8];
  __shared__ float sm_red_u[2][2][3][8];

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int tid = threadIdx.x;
  quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int q = quant::vtq::lane_quadpair(lane), j = quant::vtq::lane_row(lane);
  const int rg = warp >> 2, sk = warp & 3;
  const int nb = n_embd >> 7;
  const int64_t tile_row_b = static_cast<int64_t>(nb) * TB;
  const int m_tiles_one = n_ff >> 3;
  const int sk4_gu_tiles = (m_tiles_one + 1) >> 1;  // 2 teams/CTA -> 32 CTAs/expert (80-96 CTAs at R=1 = 100% 80-SM 1-wave!)
  const int stride = static_cast<int>(gridDim.x);
  int first_ct = static_cast<int>(blockIdx.x);

  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    for (int ec = e0; ec < e1; ec += 2) {
      const int nc = min(2, e1 - ec);
      const VtqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
      const VtqAct128* xq1 = (nc == 2) ? (xq + static_cast<int64_t>(ent_tok[ec + 1]) * nb) : nullptr;
      for (int ct = first_ct; ct < sk4_gu_tiles; ct += stride) {
        const int mt_loc = ct * 2 + rg;
        const bool valid = mt_loc < m_tiles_one;
        const int mt_c = valid ? mt_loc : (m_tiles_one - 1);
        const uint8_t* tg = base + static_cast<int64_t>(mt_c) * tile_row_b;
        const uint8_t* tu = tg + up_off;

        float g0 = 0.f, u0 = 0.f, g1 = 0.f, u1 = 0.f;
        for (int b = sk; b < nb; b += 4) {
          const VtqAct128* ax0 = xq0 + b;
          const int4 x00 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 0);
          const int4 x01 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 1);
          const int32_t sq0 = static_cast<int32_t>(__ldg(&ax0->sum_q[q])) << 7;
          const float sc0 = 0.5f * __ldg(&ax0->scale);

          int4 x10 = make_int4(0, 0, 0, 0), x11 = make_int4(0, 0, 0, 0);
          int32_t sq1 = 0;
          float sc1 = 0.f;
          if (nc == 2) {
            const VtqAct128* ax1 = xq1 + b;
            x10 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 0);
            x11 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 1);
            sq1 = static_cast<int32_t>(__ldg(&ax1->sum_q[q])) << 7;
            sc1 = 0.5f * __ldg(&ax1->scale);
          }

          // Gate super-tile:
          {
            float dg;
            uint32_t mw[8];
            quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tg + static_cast<int64_t>(b) * TB, lane, sm_lut, dg, mw);
            int32_t is0 = dp4a_u8s8(mw[0], x00.x, 0);
            is0 = dp4a_u8s8(mw[1], x00.y, is0); is0 = dp4a_u8s8(mw[2], x00.z, is0); is0 = dp4a_u8s8(mw[3], x00.w, is0);
            is0 = dp4a_u8s8(mw[4], x01.x, is0); is0 = dp4a_u8s8(mw[5], x01.y, is0); is0 = dp4a_u8s8(mw[6], x01.z, is0);
            is0 = dp4a_u8s8(mw[7], x01.w, is0);
            int32_t df0 = is0 - sq0;
            df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 4);
            df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 8);
            if (q == 0) g0 += static_cast<float>(df0) * (dg * sc0);
            if (nc == 2) {
              int32_t is1 = dp4a_u8s8(mw[0], x10.x, 0);
              is1 = dp4a_u8s8(mw[1], x10.y, is1); is1 = dp4a_u8s8(mw[2], x10.z, is1); is1 = dp4a_u8s8(mw[3], x10.w, is1);
              is1 = dp4a_u8s8(mw[4], x11.x, is1); is1 = dp4a_u8s8(mw[5], x11.y, is1); is1 = dp4a_u8s8(mw[6], x11.z, is1);
              is1 = dp4a_u8s8(mw[7], x11.w, is1);
              int32_t df1 = is1 - sq1;
              df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 4);
              df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 8);
              if (q == 0) g1 += static_cast<float>(df1) * (dg * sc1);
            }
          }
          // Up super-tile (reusing x00, x01, x10, x11 in registers!):
          {
            float du;
            uint32_t mw[8];
            quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tu + static_cast<int64_t>(b) * TB, lane, sm_lut, du, mw);
            int32_t is0 = dp4a_u8s8(mw[0], x00.x, 0);
            is0 = dp4a_u8s8(mw[1], x00.y, is0); is0 = dp4a_u8s8(mw[2], x00.z, is0); is0 = dp4a_u8s8(mw[3], x00.w, is0);
            is0 = dp4a_u8s8(mw[4], x01.x, is0); is0 = dp4a_u8s8(mw[5], x01.y, is0); is0 = dp4a_u8s8(mw[6], x01.z, is0);
            is0 = dp4a_u8s8(mw[7], x01.w, is0);
            int32_t df0 = is0 - sq0;
            df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 4);
            df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 8);
            if (q == 0) u0 += static_cast<float>(df0) * (du * sc0);
            if (nc == 2) {
              int32_t is1 = dp4a_u8s8(mw[0], x10.x, 0);
              is1 = dp4a_u8s8(mw[1], x10.y, is1); is1 = dp4a_u8s8(mw[2], x10.z, is1); is1 = dp4a_u8s8(mw[3], x10.w, is1);
              is1 = dp4a_u8s8(mw[4], x11.x, is1); is1 = dp4a_u8s8(mw[5], x11.y, is1); is1 = dp4a_u8s8(mw[6], x11.z, is1);
              is1 = dp4a_u8s8(mw[7], x11.w, is1);
              int32_t df1 = is1 - sq1;
              df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 4);
              df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 8);
              if (q == 0) u1 += static_cast<float>(df1) * (du * sc1);
            }
          }
        }
        if (sk > 0 && q == 0) {
          sm_red_g[rg][0][sk - 1][j] = g0;
          sm_red_u[rg][0][sk - 1][j] = u0;
          if (nc == 2) {
            sm_red_g[rg][1][sk - 1][j] = g1;
            sm_red_u[rg][1][sk - 1][j] = u1;
          }
        }
        __syncthreads();
        if (sk == 0 && valid && q == 0) {
          gate_out[static_cast<int64_t>(ec) * n_ff + mt_loc * 8 + j] =
              ((g0 + sm_red_g[rg][0][0][j]) + sm_red_g[rg][0][1][j]) + sm_red_g[rg][0][2][j];
          up_out[static_cast<int64_t>(ec) * n_ff + mt_loc * 8 + j] =
              ((u0 + sm_red_u[rg][0][0][j]) + sm_red_u[rg][0][1][j]) + sm_red_u[rg][0][2][j];
          if (nc == 2) {
            gate_out[static_cast<int64_t>(ec + 1) * n_ff + mt_loc * 8 + j] =
                ((g1 + sm_red_g[rg][1][0][j]) + sm_red_g[rg][1][1][j]) + sm_red_g[rg][1][2][j];
            up_out[static_cast<int64_t>(ec + 1) * n_ff + mt_loc * 8 + j] =
                ((u1 + sm_red_u[rg][1][0][j]) + sm_red_u[rg][1][1][j]) + sm_red_u[rg][1][2][j];
          }
        }
        __syncthreads();
      }
      first_ct -= sk4_gu_tiles;
      while (first_ct < 0) first_ct += stride;
    }
  }
}

// Grouped Gate+Up Pre-Swizzled Quadpair Kernel for rows >= 3 (100% Barrier-Free Inner Loop, STACK:0, LDC:0):
template <int VTYPE>
__global__ void __launch_bounds__(256, 3)
vtq_hc3_gulop_qp_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                        const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                        const VtqAct128* __restrict__ xq, int64_t up_off,
                        int n_ff, int n_embd, float* __restrict__ gate_out, float* __restrict__ up_out) {
  constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
  constexpr int kGrpNcMax = 8;

  __shared__ quant::vtq::VtqSmemLut<VTYPE> sm_lut;

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int tid = threadIdx.x;
  quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = quant::vtq::lane_quadpair(lane);
  const int j = quant::vtq::lane_row(lane);

  const int nb = n_embd >> 7;
  const int64_t tile_row_b = static_cast<int64_t>(nb) * TB;
  const int m_tiles_one = n_ff >> 3;
  const int total_m_tiles = 2 * m_tiles_one;
  const int stride = static_cast<int>(gridDim.x);

  int first_ct = static_cast<int>(blockIdx.x);
  const int cta_tiles = (total_m_tiles + 7) >> 3;  // 8 warps x 8 rows = 64 rows/CTA (barrier-free!)
  const int gu_tiles = (m_tiles_one + 7) >> 3;     // 8 warps x (8 gate + 8 up rows) = 2x activation reuse!

  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);

    for (int ec = e0; ec < e1; ec += kGrpNcMax) {
      const int nc = min(kGrpNcMax, e1 - ec);

      if (nc <= 2) {
        // Barrier-free 8-warp Fused Gate&Up (2x Act Reuse + 2-token Weight Reuse dp4a, 0 __syncthreads!):
        const VtqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
        const VtqAct128* xq1 = (nc == 2) ? (xq + static_cast<int64_t>(ent_tok[ec + 1]) * nb) : nullptr;
        for (int ct = first_ct; ct < gu_tiles; ct += stride) {
          const int mt_loc = ct * 8 + warp;
          const bool valid = mt_loc < m_tiles_one;
          const int mt_c = valid ? mt_loc : (m_tiles_one - 1);
          const uint8_t* tg = base + static_cast<int64_t>(mt_c) * tile_row_b;
          const uint8_t* tu = tg + up_off;

          float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
          for (int b = 0; b < nb; ++b) {
            const VtqAct128* ax0 = xq0 + b;
            const int4 x00 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 0);
            const int4 x01 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 1);
            const int32_t sq0 = static_cast<int32_t>(__ldg(&ax0->sum_q[q])) << 7;
            const float sc0 = 0.5f * __ldg(&ax0->scale);

            int4 x10 = make_int4(0, 0, 0, 0), x11 = make_int4(0, 0, 0, 0);
            int32_t sq1 = 0;
            float sc1 = 0.f;
            if (nc == 2) {
              const VtqAct128* ax1 = xq1 + b;
              x10 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 0);
              x11 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 1);
              sq1 = static_cast<int32_t>(__ldg(&ax1->sum_q[q])) << 7;
              sc1 = 0.5f * __ldg(&ax1->scale);
            }

            {
              float dg;
              uint32_t mw[8];
              quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tg + static_cast<int64_t>(b) * TB, lane, sm_lut, dg, mw);
              int32_t is0 = dp4a_u8s8(mw[0], x00.x, 0);
              is0 = dp4a_u8s8(mw[1], x00.y, is0); is0 = dp4a_u8s8(mw[2], x00.z, is0); is0 = dp4a_u8s8(mw[3], x00.w, is0);
              is0 = dp4a_u8s8(mw[4], x01.x, is0); is0 = dp4a_u8s8(mw[5], x01.y, is0); is0 = dp4a_u8s8(mw[6], x01.z, is0);
              is0 = dp4a_u8s8(mw[7], x01.w, is0);
              int32_t df0 = is0 - sq0;
              df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 4);
              df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 8);
              if (q == 0) g0 += static_cast<float>(df0) * (dg * sc0);
              if (nc == 2) {
                int32_t is1 = dp4a_u8s8(mw[0], x10.x, 0);
                is1 = dp4a_u8s8(mw[1], x10.y, is1); is1 = dp4a_u8s8(mw[2], x10.z, is1); is1 = dp4a_u8s8(mw[3], x10.w, is1);
                is1 = dp4a_u8s8(mw[4], x11.x, is1); is1 = dp4a_u8s8(mw[5], x11.y, is1); is1 = dp4a_u8s8(mw[6], x11.z, is1);
                is1 = dp4a_u8s8(mw[7], x11.w, is1);
                int32_t df1 = is1 - sq1;
                df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 4);
                df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 8);
                if (q == 0) g1 += static_cast<float>(df1) * (dg * sc1);
              }
            }
            {
              float du;
              uint32_t mw[8];
              quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tu + static_cast<int64_t>(b) * TB, lane, sm_lut, du, mw);
              int32_t is0 = dp4a_u8s8(mw[0], x00.x, 0);
              is0 = dp4a_u8s8(mw[1], x00.y, is0); is0 = dp4a_u8s8(mw[2], x00.z, is0); is0 = dp4a_u8s8(mw[3], x00.w, is0);
              is0 = dp4a_u8s8(mw[4], x01.x, is0); is0 = dp4a_u8s8(mw[5], x01.y, is0); is0 = dp4a_u8s8(mw[6], x01.z, is0);
              is0 = dp4a_u8s8(mw[7], x01.w, is0);
              int32_t df0 = is0 - sq0;
              df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 4);
              df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 8);
              if (q == 0) u0 += static_cast<float>(df0) * (du * sc0);
              if (nc == 2) {
                int32_t is1 = dp4a_u8s8(mw[0], x10.x, 0);
                is1 = dp4a_u8s8(mw[1], x10.y, is1); is1 = dp4a_u8s8(mw[2], x10.z, is1); is1 = dp4a_u8s8(mw[3], x10.w, is1);
                is1 = dp4a_u8s8(mw[4], x11.x, is1); is1 = dp4a_u8s8(mw[5], x11.y, is1); is1 = dp4a_u8s8(mw[6], x11.z, is1);
                is1 = dp4a_u8s8(mw[7], x11.w, is1);
                int32_t df1 = is1 - sq1;
                df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 4);
                df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 8);
                if (q == 0) u1 += static_cast<float>(df1) * (du * sc1);
              }
            }
          }
          if (valid && q == 0) {
            gate_out[static_cast<int64_t>(ec) * n_ff + mt_loc * 8 + j] = g0;
            up_out[static_cast<int64_t>(ec) * n_ff + mt_loc * 8 + j] = u0;
            if (nc == 2) {
              gate_out[static_cast<int64_t>(ec + 1) * n_ff + mt_loc * 8 + j] = g1;
              up_out[static_cast<int64_t>(ec + 1) * n_ff + mt_loc * 8 + j] = u1;
            }
          }
        }
        first_ct -= gu_tiles;
        while (first_ct < 0) first_ct += stride;
      } else {
        // nc in 3..8: Volta HMMA mma.sync.aligned.m8n8k4 Tensor Core path (8 rows x up to 8 tokens in 1 pass!)
        const int tok_j = (j < nc) ? ent_tok[ec + j] : -1;
        for (int ct = first_ct; ct < cta_tiles; ct += stride) {
          const int mt = ct * 8 + warp;
          const bool valid = mt < total_m_tiles;
          const int mt_c = valid ? mt : (total_m_tiles - 1);
          const bool is_up = mt_c >= m_tiles_one;
          const int mt_loc = is_up ? (mt_c - m_tiles_one) : mt_c;
          const uint8_t* tbase = base + (is_up ? up_off : 0) + static_cast<int64_t>(mt_loc) * tile_row_b;

          float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          for (int b = 0; b < nb; ++b) {
            float d_row_j;
            uint32_t mw[8];
            quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tbase + static_cast<int64_t>(b) * TB, lane, sm_lut, d_row_j, mw);
            float sub_d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const VtqAct128* ax = (tok_j >= 0) ? (xq + static_cast<int64_t>(tok_j) * nb + b) : nullptr;
            {
              const int4 x0 = ax ? __ldg(reinterpret_cast<const int4*>(ax->qs[q]) + 0) : make_int4(0, 0, 0, 0);
              const int32_t xw0[4] = {x0.x, x0.y, x0.z, x0.w};
#pragma unroll
              for (int w = 0; w < 4; ++w) {
                uint32_t a0, a1, b0, b1;
                quant::vtq::bytes4_to_half2x2_0x6000(mw[w], a0, a1);
                s8x4_to_half2x2(xw0[w], b0, b1);
                vtq_mma_m8n8k4(sub_d, a0, a1, b0, b1);
              }
            }
            {
              const int4 x1 = ax ? __ldg(reinterpret_cast<const int4*>(ax->qs[q]) + 1) : make_int4(0, 0, 0, 0);
              const int32_t xw1[4] = {x1.x, x1.y, x1.z, x1.w};
#pragma unroll
              for (int w = 0; w < 4; ++w) {
                uint32_t a0, a1, b0, b1;
                quant::vtq::bytes4_to_half2x2_0x6000(mw[4 + w], a0, a1);
                s8x4_to_half2x2(xw1[w], b0, b1);
                vtq_mma_m8n8k4(sub_d, a0, a1, b0, b1);
              }
            }
            const int rDa_l = (lane & 1) + 4 * (lane >> 4);
            const float fa = __shfl_sync(0xFFFFFFFFu, d_row_j, 4 * q + (rDa_l & 3) + 16 * (rDa_l >> 2));
            const float fb = __shfl_sync(0xFFFFFFFFu, d_row_j, 4 * q + ((rDa_l + 2) & 3) + 16 * ((rDa_l + 2) >> 2));
            const float xsc_j = ax ? __ldg(&ax->scale) : 0.0f;
            const int cBase = 4 * q + (lane & 2);
            const float xsc0 = __shfl_sync(0xFFFFFFFFu, xsc_j, cBase + 0);
            const float xsc1 = __shfl_sync(0xFFFFFFFFu, xsc_j, cBase + 1);
            const float xsc2 = __shfl_sync(0xFFFFFFFFu, xsc_j, cBase + 16);
            const float xsc3 = __shfl_sync(0xFFFFFFFFu, xsc_j, cBase + 17);
            acc[0] = fmaf(fa * xsc0, sub_d[0], acc[0]);
            acc[1] = fmaf(fa * xsc1, sub_d[1], acc[1]);
            acc[2] = fmaf(fb * xsc0, sub_d[2], acc[2]);
            acc[3] = fmaf(fb * xsc1, sub_d[3], acc[3]);
            acc[4] = fmaf(fa * xsc2, sub_d[4], acc[4]);
            acc[5] = fmaf(fa * xsc3, sub_d[5], acc[5]);
            acc[6] = fmaf(fb * xsc2, sub_d[6], acc[6]);
            acc[7] = fmaf(fb * xsc3, sub_d[7], acc[7]);
          }

#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 8);
          }
          if (valid && q == 0) {
            const int rDa = (lane & 1) + 4 * (lane >> 4);
            const int rDb = rDa + 2;
            float* dst = (is_up ? up_out : gate_out) + mt_loc * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int cD = (lane & 2) + (i & 1) + 4 * (i >> 2);
              const int rD = (i & 2) ? rDb : rDa;
              if (cD < nc) {
                dst[static_cast<int64_t>(ec + cD) * n_ff + rD] = acc[i];
              }
            }
          }
        }
        first_ct -= cta_tiles;
        while (first_ct < 0) first_ct += stride;
      }
    }
  }
}

// 1-Wave Dedicated Grouped Expert Down QP Kernel for n_ff == 512 (nb == 4, Qwen4):
// 4 warps/CTA = 32 output rows/CTA -> 64 CTAs for H=2048 (<= 80 SMs = 100% 1-Wave, 0 tail!),
// SMEM-cached VtqAct128 (8 * 4 * 144 B = 4.5 KB SMEM -> 4 CTAs/SM), GRP_NC_MAX = 8 Volta HMMA!
template <int VTYPE>
__global__ void __launch_bounds__(128, 4)
vtq_hc3_exp_down_nb4_qp_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                               const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                               const VtqAct128* __restrict__ hq, int64_t down_off,
                               int n_embd, float* __restrict__ dbuf) {
  constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
  constexpr int kGrpNcMax = 8;

  __shared__ quant::vtq::VtqSmemLut<VTYPE> sm_lut;
  __shared__ VtqAct128 sm_hq[kGrpNcMax][4];

  const int ng = *n_groups_ptr;
  if (ng <= 0) return;

  const int tid = threadIdx.x;
  quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, 128);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = quant::vtq::lane_quadpair(lane);
  const int j = quant::vtq::lane_row(lane);
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  const int mt = static_cast<int>(blockIdx.x) * 4 + warp;  // 32 rows/CTA
  const int total_m_tiles = n_embd >> 3;
  const bool valid = mt < total_m_tiles;
  const int mt_c = valid ? mt : (total_m_tiles - 1);
  const int64_t tile_row_b = 4 * static_cast<int64_t>(TB);

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* tbase = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off + static_cast<int64_t>(mt_c) * tile_row_b;

    for (int ec = e0; ec < e1; ec += kGrpNcMax) {
      const int nc = min(kGrpNcMax, e1 - ec);
      const int nwords = nc * (4 * 36);
      const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(hq + static_cast<int64_t>(ec) * 4);
      uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(&sm_hq[0][0]);
      for (int wi = tid; wi < nwords; wi += 128) dst_u32[wi] = __ldg(src_u32 + wi);
      __syncthreads();

      if (valid) {
        if (nc <= 2) {
          float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            float d_row_j;
            uint32_t mw[8];
            quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tbase + b * TB, lane, sm_lut, d_row_j, mw);
            {
              const int4 x0 = *reinterpret_cast<const int4*>(&sm_hq[0][b].qs[q][0]);
              const int4 x1 = *reinterpret_cast<const int4*>(&sm_hq[0][b].qs[q][4]);
              int32_t isum = dp4a_u8s8(mw[0], x0.x, 0);
              isum = dp4a_u8s8(mw[1], x0.y, isum);
              isum = dp4a_u8s8(mw[2], x0.z, isum);
              isum = dp4a_u8s8(mw[3], x0.w, isum);
              isum = dp4a_u8s8(mw[4], x1.x, isum);
              isum = dp4a_u8s8(mw[5], x1.y, isum);
              isum = dp4a_u8s8(mw[6], x1.z, isum);
              isum = dp4a_u8s8(mw[7], x1.w, isum);
              int32_t diff = isum - (static_cast<int32_t>(sm_hq[0][b].sum_q[q]) << 7);
              diff += __shfl_xor_sync(0xFFFFFFFFu, diff, 4);
              diff += __shfl_xor_sync(0xFFFFFFFFu, diff, 8);
              if (q == 0) acc0 += static_cast<float>(diff) * (0.5f * d_row_j * sm_hq[0][b].scale);
            }
            if (nc == 2) {
              const int4 x0 = *reinterpret_cast<const int4*>(&sm_hq[1][b].qs[q][0]);
              const int4 x1 = *reinterpret_cast<const int4*>(&sm_hq[1][b].qs[q][4]);
              int32_t isum = dp4a_u8s8(mw[0], x0.x, 0);
              isum = dp4a_u8s8(mw[1], x0.y, isum);
              isum = dp4a_u8s8(mw[2], x0.z, isum);
              isum = dp4a_u8s8(mw[3], x0.w, isum);
              isum = dp4a_u8s8(mw[4], x1.x, isum);
              isum = dp4a_u8s8(mw[5], x1.y, isum);
              isum = dp4a_u8s8(mw[6], x1.z, isum);
              isum = dp4a_u8s8(mw[7], x1.w, isum);
              int32_t diff = isum - (static_cast<int32_t>(sm_hq[1][b].sum_q[q]) << 7);
              diff += __shfl_xor_sync(0xFFFFFFFFu, diff, 4);
              diff += __shfl_xor_sync(0xFFFFFFFFu, diff, 8);
              if (q == 0) acc1 += static_cast<float>(diff) * (0.5f * d_row_j * sm_hq[1][b].scale);
            }
          }
          if (q == 0) {
            dbuf[static_cast<int64_t>(ent_dst[ec]) * n_embd + mt * 8 + j] = acc0;
            if (nc == 2) dbuf[static_cast<int64_t>(ent_dst[ec + 1]) * n_embd + mt * 8 + j] = acc1;
          }
        } else {
          float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
          for (int b = 0; b < 4; ++b) {
            float d_row_j;
            uint32_t mw[8];
            quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tbase + b * TB, lane, sm_lut, d_row_j, mw);
            const float fa = __shfl_sync(0xFFFFFFFFu, d_row_j, srcA);
            const float fb = __shfl_sync(0xFFFFFFFFu, d_row_j, srcB);

            int4 x0 = make_int4(0, 0, 0, 0), x1 = make_int4(0, 0, 0, 0);
            float hsc_j = 0.0f;
            if (j < nc) {
              x0 = *reinterpret_cast<const int4*>(&sm_hq[j][b].qs[q][0]);
              x1 = *reinterpret_cast<const int4*>(&sm_hq[j][b].qs[q][4]);
              hsc_j = sm_hq[j][b].scale;
            }
            float sub_d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
              uint32_t a0, a1, b0, b1;
              quant::vtq::bytes4_to_half2x2_0x6000(mw[w], a0, a1);
              s8x4_to_half2x2(xw[w], b0, b1);
              vtq_mma_m8n8k4(sub_d, a0, a1, b0, b1);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int cD = (lane & 2) + (i & 1) + 4 * (i >> 2);
              const int srcC = 4 * q + (cD & 3) + 16 * (cD >> 2);
              const float hsc = __shfl_sync(0xFFFFFFFFu, hsc_j, srcC);
              acc[i] = fmaf(((i & 2) ? fb : fa) * hsc, sub_d[i], acc[i]);
            }
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 8);
          }
          if (q == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int cD = (lane & 2) + (i & 1) + 4 * (i >> 2);
              const int rD = (i & 2) ? rDb : rDa;
              if (cD < nc) {
                dbuf[static_cast<int64_t>(ent_dst[ec + cD]) * n_embd + mt * 8 + rD] = acc[i];
              }
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

// General nb Grouped Expert Down QP Kernel (any n_ff % 128 == 0, ZERO SMEM, GRP_NC_MAX = 8 Volta HMMA):
template <int VTYPE>
__global__ void __launch_bounds__(128, 4)
vtq_hc3_exp_down_qp_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                           const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                           const VtqAct128* __restrict__ hq, int64_t down_off,
                           int n_ff, int n_embd, float* __restrict__ dbuf) {
  constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
  constexpr int kGrpNcMax = 8;

  const int ng = *n_groups_ptr;
  if (ng <= 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q = quant::vtq::lane_quadpair(lane);
  const int j = quant::vtq::lane_row(lane);
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  const int nb = n_ff >> 7;
  const int mt = static_cast<int>(blockIdx.x) * 4 + warp;
  const int total_m_tiles = n_embd >> 3;
  const bool valid = mt < total_m_tiles;
  const int mt_c = valid ? mt : (total_m_tiles - 1);
  const int64_t tile_row_b = static_cast<int64_t>(nb) * TB;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const uint8_t* tbase = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off + static_cast<int64_t>(mt_c) * tile_row_b;

    for (int ec = e0; ec < e1; ec += kGrpNcMax) {
      const int nc = min(kGrpNcMax, e1 - ec);
      if (!valid) continue;
      if (nc == 1) {
        const VtqAct128* hq0 = hq + static_cast<int64_t>(ec) * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
          float d_row_j;
          uint32_t mw[8];
          quant::vtq::vtq_load_decode_lane_qp<VTYPE, true>(tbase + static_cast<int64_t>(b) * TB, lane, d_row_j, mw);
          const VtqAct128* ah = hq0 + b;
          const int4 x0 = __ldg(reinterpret_cast<const int4*>(ah->qs[q]) + 0);
          const int4 x1 = __ldg(reinterpret_cast<const int4*>(ah->qs[q]) + 1);
          int32_t isum = dp4a_u8s8(mw[0], x0.x, 0);
          isum = dp4a_u8s8(mw[1], x0.y, isum);
          isum = dp4a_u8s8(mw[2], x0.z, isum);
          isum = dp4a_u8s8(mw[3], x0.w, isum);
          isum = dp4a_u8s8(mw[4], x1.x, isum);
          isum = dp4a_u8s8(mw[5], x1.y, isum);
          isum = dp4a_u8s8(mw[6], x1.z, isum);
          isum = dp4a_u8s8(mw[7], x1.w, isum);
          int32_t diff = isum - (static_cast<int32_t>(__ldg(&ah->sum_q[q])) << 7);
          diff += __shfl_xor_sync(0xFFFFFFFFu, diff, 4);
          diff += __shfl_xor_sync(0xFFFFFFFFu, diff, 8);
          if (q == 0) acc += static_cast<float>(diff) * (0.5f * d_row_j * __ldg(&ah->scale));
        }
        if (q == 0) dbuf[static_cast<int64_t>(ent_dst[ec]) * n_embd + mt * 8 + j] = acc;
      } else {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
          float d_row_j;
          uint32_t mw[8];
          quant::vtq::vtq_load_decode_lane_qp<VTYPE, true>(tbase + static_cast<int64_t>(b) * TB, lane, d_row_j, mw);
          const float fa = __shfl_sync(0xFFFFFFFFu, d_row_j, srcA);
          const float fb = __shfl_sync(0xFFFFFFFFu, d_row_j, srcB);
          int4 x0 = make_int4(0, 0, 0, 0), x1 = make_int4(0, 0, 0, 0);
          float hsc_j = 0.0f;
          if (j < nc) {
            const VtqAct128* ah = hq + static_cast<int64_t>(ec + j) * nb + b;
            x0 = __ldg(reinterpret_cast<const int4*>(ah->qs[q]) + 0);
            x1 = __ldg(reinterpret_cast<const int4*>(ah->qs[q]) + 1);
            hsc_j = __ldg(&ah->scale);
          }
          float sub_d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          const int32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            uint32_t a0, a1, b0, b1;
            quant::vtq::bytes4_to_half2x2_0x6000(mw[w], a0, a1);
            s8x4_to_half2x2(xw[w], b0, b1);
            vtq_mma_m8n8k4(sub_d, a0, a1, b0, b1);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int cD = (lane & 2) + (i & 1) + 4 * (i >> 2);
            const int srcC = 4 * q + (cD & 3) + 16 * (cD >> 2);
            const float hsc = __shfl_sync(0xFFFFFFFFu, hsc_j, srcC);
            acc[i] = fmaf(((i & 2) ? fb : fa) * hsc, sub_d[i], acc[i]);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 4);
          acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 8);
        }
        if (q == 0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int cD = (lane & 2) + (i & 1) + 4 * (i >> 2);
            const int rD = (i & 2) ? rDb : rDa;
            if (cD < nc) dbuf[static_cast<int64_t>(ent_dst[ec + cD]) * n_embd + mt * 8 + rD] = acc[i];
          }
        }
      }
    }
  }
}

// Canonical (non-QP) HC3 fallback kernels (used when fitq_sp/qp is explicitly disabled via --disable fitq_sp):
template <int VTYPE>
__global__ void __launch_bounds__(256, 3)
vtq_hc3_gulop_canon_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                           const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                           const VtqAct128* __restrict__ xq, int64_t up_off, int64_t gu_row,
                           int n_ff, int n_embd, float* __restrict__ gate_out, float* __restrict__ up_out) {
  constexpr int BB = quant::vtq::Traits<VTYPE>::kBlockBytes;
  __shared__ uint8_t sm_w[8][4 * BB + 16];

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int bi = lane >> 2, q_sl = lane & 3;
  const int nb = n_embd >> 7;
  const int total_rows = 2 * n_ff;
  const int row_tiles = (total_rows + 7) >> 3;
  const int stride = static_cast<int>(gridDim.x);
  int first_rt = static_cast<int>(blockIdx.x);

  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    for (int ec = e0; ec < e1; ++ec) {
      const VtqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
      for (int rt = first_rt; rt < row_tiles; rt += stride) {
        const int row = rt * 8 + warp;
        const bool valid = row < total_rows;
        const int rc = valid ? row : (total_rows - 1);
        const bool is_up = rc >= n_ff;
        const int j = is_up ? (rc - n_ff) : rc;
        const uint8_t* w_ptr = base + (is_up ? up_off : 0) + static_cast<int64_t>(j) * gu_row;
        float acc0 = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int nbytes = rem * BB;
          for (int i = lane * 2; i < nbytes; i += 64)
            *reinterpret_cast<uint16_t*>(sm_w[warp] + i) = __ldg(reinterpret_cast<const uint16_t*>(w_ptr + static_cast<int64_t>(b0) * BB + i));
          __syncwarp();
          float v = 0.0f;
          if (bi < rem) {
            const uint8_t* blk = sm_w[warp] + bi * BB;
            const float sc = quant::vtq::f16_to_f32(quant::vtq::rd_u16_le(blk));
            uint32_t mw[8];
            quant::vtq::decode_slice_canonical<VTYPE>(blk + 2, q_sl, mw);
            const VtqAct128* ax = xq0 + (b0 + bi);
            const int4 x0 = __ldg(reinterpret_cast<const int4*>(ax->qs[q_sl]) + 0);
            const int4 x1 = __ldg(reinterpret_cast<const int4*>(ax->qs[q_sl]) + 1);
            int32_t isum = dp4a_u8s8(mw[0], x0.x, 0);
            isum = dp4a_u8s8(mw[1], x0.y, isum);
            isum = dp4a_u8s8(mw[2], x0.z, isum);
            isum = dp4a_u8s8(mw[3], x0.w, isum);
            isum = dp4a_u8s8(mw[4], x1.x, isum);
            isum = dp4a_u8s8(mw[5], x1.y, isum);
            isum = dp4a_u8s8(mw[6], x1.z, isum);
            isum = dp4a_u8s8(mw[7], x1.w, isum);
            const int32_t diff = isum - (static_cast<int32_t>(__ldg(&ax->sum_q[q_sl])) << 7);
            v = static_cast<float>(diff) * (0.5f * sc * __ldg(&ax->scale));
          }
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          acc0 += v;
          __syncwarp();
        }
        if (valid && lane == 0) (is_up ? up_out : gate_out)[static_cast<int64_t>(ec) * n_ff + j] = acc0;
      }
      first_rt -= row_tiles;
      while (first_rt < 0) first_rt += stride;
    }
  }
}

template <int VTYPE>
__global__ void __launch_bounds__(256, 3)
vtq_hc3_exp_down_canon_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                              const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                              const VtqAct128* __restrict__ hq, int64_t down_off, int64_t d_row,
                              int n_ff, int n_embd, float* __restrict__ dbuf) {
  constexpr int BB = quant::vtq::Traits<VTYPE>::kBlockBytes;
  __shared__ uint8_t sm_w[8][4 * BB + 16];

  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int bi = lane >> 2, q_sl = lane & 3;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < n_embd;
  const int oc = valid ? o : (n_embd - 1);
  const int nb = n_ff >> 7;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off + static_cast<int64_t>(oc) * d_row;
    for (int ec = e0; ec < e1; ++ec) {
      const VtqAct128* hq0 = hq + static_cast<int64_t>(ec) * nb;
      float acc0 = 0.0f;
      for (int b0 = 0; b0 < nb; b0 += 4) {
        const int rem = min(4, nb - b0);
        const int nbytes = rem * BB;
        for (int i = lane * 2; i < nbytes; i += 64)
          *reinterpret_cast<uint16_t*>(sm_w[warp] + i) = __ldg(reinterpret_cast<const uint16_t*>(wrow + static_cast<int64_t>(b0) * BB + i));
        __syncwarp();
        float v = 0.0f;
        if (bi < rem) {
          const uint8_t* blk = sm_w[warp] + bi * BB;
          const float sc = quant::vtq::f16_to_f32(quant::vtq::rd_u16_le(blk));
          uint32_t mw[8];
          quant::vtq::decode_slice_canonical<VTYPE>(blk + 2, q_sl, mw);
          const VtqAct128* ah = hq0 + (b0 + bi);
          const int4 x0 = __ldg(reinterpret_cast<const int4*>(ah->qs[q_sl]) + 0);
          const int4 x1 = __ldg(reinterpret_cast<const int4*>(ah->qs[q_sl]) + 1);
          int32_t isum = dp4a_u8s8(mw[0], x0.x, 0);
          isum = dp4a_u8s8(mw[1], x0.y, isum);
          isum = dp4a_u8s8(mw[2], x0.z, isum);
          isum = dp4a_u8s8(mw[3], x0.w, isum);
          isum = dp4a_u8s8(mw[4], x1.x, isum);
          isum = dp4a_u8s8(mw[5], x1.y, isum);
          isum = dp4a_u8s8(mw[6], x1.z, isum);
          isum = dp4a_u8s8(mw[7], x1.w, isum);
          const int32_t diff = isum - (static_cast<int32_t>(__ldg(&ah->sum_q[q_sl])) << 7);
          v = static_cast<float>(diff) * (0.5f * sc * __ldg(&ah->scale));
        }
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        acc0 += v;
        __syncwarp();
      }
      if (valid && lane == 0) dbuf[static_cast<int64_t>(ent_dst[ec]) * n_embd + o] = acc0;
    }
  }
}

}  // namespace vx::kern::vtq_k
