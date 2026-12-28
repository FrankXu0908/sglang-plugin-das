using Epoch = unsigned long long;
struct Signals {
  Epoch *ptr[4];
};

template <int Size>
__global__ void rendezvous(Signals peers, int rank, Epoch step, Epoch timeout) {
  int t = threadIdx.x;
  Epoch *local = peers.ptr[rank];
  if (t >= Size || t == rank)
    return;
  __hip_atomic_store(peers.ptr[t] + 16 * rank, step, __ATOMIC_RELEASE,
                     __HIP_MEMORY_SCOPE_SYSTEM);
  Epoch start = wall_clock64();
  while (__hip_atomic_load(local + 16 * t, __ATOMIC_ACQUIRE,
                           __HIP_MEMORY_SCOPE_SYSTEM) < step) {
    if (wall_clock64() - start >= timeout)
      __builtin_trap();
    __builtin_amdgcn_s_sleep(1);
  }
}

__global__ void merge_send(const U4 *x, Destinations peers, int rank, int n) {
  unsigned i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n * 448)
    return;
  unsigned row = i / 448, group = i / 112 % 4, col = i % 112;
  peers.ptr[group][(row * 4 + rank) * 112 + col] =
      x[(group * n + row) * 112 + col];
}

extern "C" int h3_ipc_alloc(void **ptr, hipIpcMemHandle_t *handle, size_t bytes,
                            int flags) {
  static_assert(sizeof(hipIpcMemHandle_t) <= 128);
  auto rc = flags
                ? hipExtMallocWithFlags(ptr, bytes, hipDeviceMallocFinegrained)
                : hipMalloc(ptr, bytes);
  if (rc != hipSuccess)
    return rc;
  if (flags && (rc = hipMemset(*ptr, 0, bytes)) != hipSuccess)
    return rc;
  return hipIpcGetMemHandle(handle, *ptr);
}

extern "C" int h3_ipc_open(void **ptr, hipIpcMemHandle_t *handle) {
  return hipIpcOpenMemHandle(ptr, *handle, hipIpcMemLazyEnablePeerAccess);
}

extern "C" int h3_ipc_close(void *ptr, int owner) {
  return owner ? hipFree(ptr) : hipIpcCloseMemHandle(ptr);
}

extern "C" int h3_ipc_peer(int rank, int peer) {
  int native = 0;
  return hipDeviceGetP2PAttribute(&native, hipDevP2PAttrNativeAtomicSupported,
                                  rank, peer) == hipSuccess &&
         native;
}

extern "C" int h3_ipc_clock_khz(int device) {
  int khz = 0;
  auto status = hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device);
  return status == hipSuccess ? khz : 0;
}

extern "C" int h3_ipc_event(hipEvent_t *event) {
  return hipEventCreateWithFlags(event, hipEventReleaseToSystem |
                                            hipEventDisableTiming);
}

extern "C" int h3_ipc_destroy(hipEvent_t event) {
  return hipEventDestroy(event);
}

extern "C" int h3_ipc_sync(Signals *peers, int rank, int size, Epoch step,
                           Epoch timeout, hipEvent_t event, hipStream_t stream) {
  auto status = hipEventRecord(event, stream);
  if (status != hipSuccess)
    return status;
  if (size == 4)
    rendezvous<4><<<1, 64, 0, stream>>>(*peers, rank, step, timeout);
  else
    rendezvous<2><<<1, 64, 0, stream>>>(*peers, rank, step, timeout);
  return hipGetLastError();
}

extern "C" int h3_ipc_adaln(U4 *x, U4 *g, U4 *b, U4 *w, U4 *shift, U4 *scale,
                            int64_t *idx, U4 *out, int stride, int n, float eps,
                            U4 *remote, hipStream_t s) {
  adanorm<true, true><<<n, 512, 0, s>>>(x, g, b, w, shift, scale, idx, out,
                                        stride, eps, remote);
  return hipGetLastError();
}
extern "C" int h3_ipc_gate(U4 *x, U4 *y, U4 *g, int64_t *idx, int stride, int n,
                           U4 *remote, hipStream_t s) {
  gate_only<256, true>
      <<<(n * 672 + 255) / 256, 256, 0, s>>>(x, y, g, idx, stride, n, remote);
  return hipGetLastError();
}
extern "C" int h3_ipc_merge(U4 *x, Destinations *p, int sp, int n,
                            hipStream_t s) {
  merge_send<<<(n * 448 + 255) / 256, 256, 0, s>>>(x, *p, sp, n);
  return hipGetLastError();
}
extern "C" int h3_ipc_qpack(U4 *q, U4 *k, U4 *v, U4 *wq, U4 *wk, U4 *cache,
                            int64_t *pos, Destinations *p, int sp, int n,
                            float eps, hipStream_t s) {
  qkv_pack<128, true><<<(n * 448 + 127) / 128, 128, 0, s>>>(
      q, k, v, wq, wk, cache, pos, nullptr, n, eps, *p, sp);
  return hipGetLastError();
}

template <int T>
__global__ void qpack_ready(const U4 *q, const U4 *k, const U4 *v, const U4 *wq,
                            const U4 *wk, const U4 *cache, const int64_t *pos,
                            Destinations peers, unsigned rank, unsigned n,
                            float eps, unsigned *ready, Epoch timeout,
                            unsigned col_tiles) {
  const unsigned t = threadIdx.x;
  for (unsigned tile = 0; tile * 256 < n; tile++) {
    unsigned long long start = wall_clock64();
    while (__hip_atomic_load(ready + tile * 16, __ATOMIC_ACQUIRE,
                             __HIP_MEMORY_SCOPE_AGENT) < col_tiles) {
      if (wall_clock64() - start > timeout)
        __builtin_trap();
      __builtin_amdgcn_s_sleep(1);
    }
    for (unsigned j = blockIdx.x * T + t; j < 256 * 448; j += gridDim.x * T) {
      unsigned row = tile * 256 + j / 448, head = j / 16 % 28, lane = t % 16;
      if (row >= n)
        continue;
      unsigned dest = ((rank * n + row) * 7 + head % 7) * 48 + lane;
      unsigned src = row * 1344 + head * 16 + lane;
      unsigned c = pos[row] * 12 + lane % 6;
      U4 a = q[src], b = k[src], val = v[src];
      U4 cos = cache[c], sin = cache[c + 6];
      U4 qa = norm_rope(a, wq[lane], cos, sin, lane, eps);
      U4 kb = norm_rope(b, wk[lane], cos, sin, lane, eps);
      auto out = peers.ptr[head / 7];
      out[dest] = qa;
      out[dest + 16] = kb;
      out[dest + 32] = val;
    }
  }
}

extern "C" int h3_ipc_qpack_ready(const U4 *q, const U4 *k, const U4 *v,
                                  const U4 *wq, const U4 *wk, const U4 *cache,
                                  const int64_t *pos, Destinations *dst,
                                  int rank, int n, float eps, unsigned *ready,
                                  Epoch timeout, unsigned col_tiles,
                                  hipStream_t stream) {
  qpack_ready<256><<<56, 256, 0, stream>>>(q, k, v, wq, wk, cache, pos, *dst,
                                           rank, n, eps, ready, timeout,
                                           col_tiles);
  return hipGetLastError();
}
