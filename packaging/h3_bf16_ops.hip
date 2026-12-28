#include <hip/hip_runtime.h>
#include <stdint.h>
using U4 = uint32_t __attribute__((ext_vector_type(4)));

using F2 = float __attribute__((ext_vector_type(2)));

__device__ __forceinline__ F2 widen(uint32_t u) {
  return F2{__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)};
}
__device__ __forceinline__ uint32_t narrow(F2 f) {
  uint32_t a = __float_as_uint(f.x), b = __float_as_uint(f.y);
  a += 0x7fff + ((a >> 16) & 1);
  b += 0x7fff + ((b >> 16) & 1);
  return __builtin_amdgcn_perm(b, a, 0x07060302);
}
__device__ __forceinline__ F2 mul(F2 a, F2 b) {
  return __builtin_hcu_pk_mul_f32(a, b);
}
__device__ __forceinline__ F2 add(F2 a, F2 b) {
  return __builtin_hcu_pk_add_f32(a, b);
}
__device__ __forceinline__ uint32_t residual(uint32_t x, uint32_t other,
                                             uint32_t gate) {
  return narrow(add(widen(x), widen(narrow(mul(widen(other), widen(gate))))));
}
__device__ __forceinline__ F2 sum4(U4 v) {
  F2 a = widen(v.x), b = widen(v.y), c = widen(v.z), d = widen(v.w);
  return add(add(mul(a, a), mul(b, b)), add(mul(c, c), mul(d, d)));
}
struct Destinations {
  U4 *ptr[4];
};

template <bool Gated, bool Reduce = false>
__global__ void adanorm(U4 *x, const U4 *gate, const U4 *other, const U4 *w,
                        const U4 *shift, const U4 *scale, const int64_t *idx,
                        U4 *out, int stride, float eps, const U4 *peer = nullptr) {
  unsigned row = blockIdx.x, t = threadIdx.x;
  unsigned offset = row * 672 + t;
  unsigned mod = idx[row] * stride + t;
  U4 first = x[offset], second = {};
  if (t < 160)
    second = x[offset + 512];
  if constexpr (Gated) {
    U4 g = gate[mod], b = other[offset], g2 = {}, b2 = {};
    U4 remote = {}, remote2 = {};
    if constexpr (Reduce) {
      remote = peer[offset];
      if (t < 160)
        remote2 = peer[offset + 512];
    }
    if (t < 160) {
      g2 = gate[mod + 512];
      b2 = other[offset + 512];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if constexpr (Reduce) {
        b[j] = narrow(add(widen(b[j]), widen(remote[j])));
        b2[j] = narrow(add(widen(b2[j]), widen(remote2[j])));
      }
      first[j] = residual(first[j], b[j], g[j]);
      second[j] = residual(second[j], b2[j], g2[j]);
    }
    x[offset] = first;
    if (t < 160)
      x[offset + 512] = second;
  }
  U4 w0 = w[t], w1 = {}, s0 = scale[mod], s1 = {}, b0 = shift[mod], b1 = {};
  if (t < 160) {
    w1 = w[t + 512];
    s1 = scale[mod + 512];
    b1 = shift[mod + 512];
  }
  F2 ps = add(sum4(first), sum4(second));
  float sum = ps.x + ps.y;

  sum += __shfl_xor(sum, 8);
  sum += __shfl_xor(sum, 4);
  sum += __shfl_xor(sum, 2);
  sum += __shfl_xor(sum, 1);
  sum += __shfl_xor(sum, 16);
  sum += __shfl_xor(sum, 32);
  __shared__ float sums[8];
  if ((t & 63) == 63)
    sums[t / 64] = sum;
  __syncthreads();
  sum = sums[0];
#pragma unroll
  for (int i = 1; i < 8; ++i)
    sum += sums[i];
  float r = __builtin_amdgcn_rsqf(__fdiv_rn(sum, 5376.f) + eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    F2 a = mul(mul(widen(first[j]), F2{r, r}), widen(w0[j]));
    F2 b = mul(mul(widen(second[j]), F2{r, r}), widen(w1[j]));
    first[j] = narrow(__builtin_hcu_pk_fma_f32(
        a, add(widen(s0[j]), F2{1.f, 1.f}), widen(b0[j])));
    second[j] = narrow(__builtin_hcu_pk_fma_f32(
        b, add(widen(s1[j]), F2{1.f, 1.f}), widen(b1[j])));
  }
  out[offset] = first;
  if (t < 160)
    out[offset + 512] = second;
}
template <int Threads>
__global__ void merge_heads(const U4 *__restrict__ a, U4 *__restrict__ out,
                            int n) {
  unsigned i = blockIdx.x * Threads + threadIdx.x;
  if (i >= n * 448)
    return;
  unsigned row = i / 448, group = i / 112 % 4, col = i % 112;
  out[i] = a[(group * n + row) * 112 + col];
}

template <int Threads, bool Reduce = false>
__global__ void gate_only(U4 *x, const U4 *other, const U4 *gate,
                          const int64_t *index, int stride, int n, const U4 *peer = nullptr) {
  unsigned i = blockIdx.x * Threads + threadIdx.x;
  if (i >= n * 672)
    return;
  unsigned r = i / 672;
  U4 a = x[i], b = other[i], g = gate[index[r] * stride + i % 672];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if constexpr (Reduce)
      b[j] = narrow(add(widen(b[j]), widen(peer[i][j])));
    a[j] = residual(a[j], b[j], g[j]);
  }
  x[i] = a;
}

template <int Threads, int Width> __global__ void swiglu(U4 *x, int n) {
  unsigned i = blockIdx.x * Threads + threadIdx.x;
  if (i >= n * Width)
    return;
  unsigned offset = i + i / Width * Width;
  U4 g = x[offset], u = x[offset + Width];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    F2 a = widen(g[j]);
    F2 act;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      float z = a[k];
      float denom = 1.f + __builtin_amdgcn_exp2f(-z * 1.4426950408889634f);
      act[k] = __fdiv_rn(z, denom);
    }
    g[j] = narrow(mul(widen(narrow(act)), widen(u[j])));
  }
  x[offset] = g;
}
__device__ __forceinline__ U4 norm_rope(U4 val, U4 weight, U4 cos, U4 sin,
                                        int lane, float eps) {
  F2 a = widen(val.x), b = widen(val.y), c = widen(val.z), d = widen(val.w);
  F2 s = F2{a.x * a.x + a.y * a.y, c.x * c.x + c.y * c.y};
  s += F2{b.x * b.x, d.x * d.x};
  s += F2{b.y * b.y, d.y * d.y};
#pragma unroll
  for (int mask = 8; mask > 0; mask >>= 1) {
    s.x += __shfl_xor(s.x, mask, 16);
    s.y += __shfl_xor(s.y, mask, 16);
  }
  float inv = __builtin_amdgcn_rsqf((s.x + s.y) * (1.f / 128) + eps);
  U4 result;
  int partner = lane < 6 ? lane + 6 : lane - 6;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    auto y = narrow(mul(mul(widen(val[j]), F2{inv, inv}), widen(weight[j])));
    uint32_t paired = __shfl(y, partner, 16);
    if (lane < 6)
      paired ^= 0x80008000u;
    F2 c = widen(narrow(mul(widen(y), widen(cos[j]))));
    F2 s = widen(narrow(mul(widen(paired), widen(sin[j]))));
    result[j] = lane < 12 ? narrow(add(c, s)) : y;
  }
  return result;
}
namespace {
constexpr int kNumHeads = 56;
constexpr int kHeadDim = 128;
constexpr int kRopeDim = 96;
constexpr int kVectorWidth = sizeof(U4) / sizeof(uint16_t);
constexpr int kLanesPerHead = kHeadDim / kVectorWidth;
constexpr int kHeadsPerBlock = 8;
constexpr int kThreads = kHeadsPerBlock * kLanesPerHead;
constexpr int kBlocksPerToken = kNumHeads / kHeadsPerBlock;
static_assert(kNumHeads % kHeadsPerBlock == 0);

__global__ void fused_qknorm_rope_single(
    U4 *q, U4 *k, const U4 *q_weight, const U4 *k_weight,
    const U4 *cos_sin_cache, const int64_t *positions, float eps) {
  const unsigned token = blockIdx.x / kBlocksPerToken;
  const unsigned head = blockIdx.x % kBlocksPerToken * kHeadsPerBlock +
                        threadIdx.x / kLanesPerHead;
  const unsigned lane = threadIdx.x % kLanesPerHead;
  const unsigned offset = (token * 3 * kNumHeads + head) * kLanesPerHead + lane;
  constexpr int kCacheWidth = kRopeDim / kVectorWidth;
  const unsigned cache_offset = positions[token] * kCacheWidth + lane % (kCacheWidth / 2);
  const U4 cos = cos_sin_cache[cache_offset];
  const U4 sin = cos_sin_cache[cache_offset + kCacheWidth / 2];
  const U4 query = q[offset], key = k[offset];
  q[offset] = norm_rope(query, q_weight[lane], cos, sin, lane, eps);
  k[offset] = norm_rope(key, k_weight[lane], cos, sin, lane, eps);
}
}

template <int Threads, bool Exchange = false>
__global__ void qkv_pack(const U4 *q, const U4 *k, const U4 *v, const U4 *wq,
                         const U4 *wk, const U4 *cache, const int64_t *pos,
                         U4 *out, int n, float eps, Destinations peers = {}, int rank = 0) {
  unsigned i = blockIdx.x * Threads + threadIdx.x;
  if (i >= n * 448)
    return;
  unsigned row = i / 448, head = i / 16 % 28, lane = i % 16;
  unsigned group = head / 7;
  if constexpr (Exchange) {
    out = peers.ptr[group];
    group = rank;
  }
  unsigned dest = ((group * n + row) * 7 + head % 7) * 48 + lane;
  unsigned src = row * 1344 + head * 16 + lane;
  unsigned c = pos[row] * 12 + lane % 6;
  U4 a = q[src], b = k[src], val = v[src];
  U4 cos = cache[c], sin = cache[c + 6];
  U4 qa = norm_rope(a, wq[lane], cos, sin, lane, eps);
  U4 kb = norm_rope(b, wk[lane], cos, sin, lane, eps);
  out[dest] = qa;
  out[dest + 16] = kb;
  out[dest + 32] = val;
}

extern "C" int h3_adaln(U4 *x, U4 *g, U4 *b, U4 *w, U4 *shift, U4 *scale,
                        int64_t *idx, U4 *out, int stride, int n, float eps,
                        hipStream_t s) {
  if (g)
    adanorm<true>
        <<<n, 512, 0, s>>>(x, g, b, w, shift, scale, idx, out, stride, eps);
  else
    adanorm<false><<<n, 512, 0, s>>>(x, nullptr, nullptr, w, shift, scale, idx,
                                     out, stride, eps);
  return hipGetLastError();
}
extern "C" int h3_gate(U4 *x, U4 *y, U4 *g, int64_t *idx, int stride, int n,
                       hipStream_t s) {
  gate_only<256><<<(n * 672 + 255) / 256, 256, 0, s>>>(x, y, g, idx, stride, n);
  return hipGetLastError();
}
extern "C" int h3_swiglu(U4 *x, int n, hipStream_t s) {
  swiglu<128, 896><<<n * 7, 128, 0, s>>>(x, n);
  return hipGetLastError();
}
extern "C" int h3_swiglu_single(U4 *x, int n, hipStream_t s) {
  swiglu<128, 1792><<<n * 14, 128, 0, s>>>(x, n);
  return hipGetLastError();
}
extern "C" int h3_merge(U4 *x, U4 *y, int n, hipStream_t s) {
  merge_heads<256><<<(n * 448 + 255) / 256, 256, 0, s>>>(x, y, n);
  return hipGetLastError();
}
extern "C" int h3_qk_single(U4 *q, U4 *k, const U4 *q_weight, const U4 *k_weight,
                            const U4 *cos_sin_cache, const int64_t *positions,
                            int num_tokens, float eps, hipStream_t stream) {
  fused_qknorm_rope_single<<<num_tokens * kBlocksPerToken, kThreads, 0, stream>>>(
      q, k, q_weight, k_weight, cos_sin_cache, positions, eps);
  return hipGetLastError();
}
extern "C" int h3_qpack(U4 *q, U4 *k, U4 *v, U4 *wq, U4 *wk, U4 *cache,
                        int64_t *pos, U4 *out, int n, float eps,
                        hipStream_t s) {
  qkv_pack<128><<<(n * 448 + 127) / 128, 128, 0, s>>>(q, k, v, wq, wk, cache,
                                                      pos, out, n, eps);
  return hipGetLastError();
}

#include "h3_ipc.h"
