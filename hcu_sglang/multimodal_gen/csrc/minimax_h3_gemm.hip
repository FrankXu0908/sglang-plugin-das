#include <hip/hip_runtime.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/threadblock_swizzle.h>

namespace {
constexpr int BufferStrideBits = 13;
constexpr int BufferStride = (1 << BufferStrideBits) / sizeof(bfloat16_t);
constexpr int Tile = 256;
constexpr int BlockK = 32;
constexpr int StageBytes = Tile * BlockK * sizeof(bfloat16_t);
constexpr int WaitFourLoads = 0x0f74;
constexpr int WaitAllLoads = 0x0f70;
constexpr int WaitLds = 0xf0ff;

struct Fragments {
    bfloat16x4_vec a[8];
    bfloat16x4_vec b[16];
};

struct Panel {
    int32x4_t resource;
    int tile;
    int rows;
    unsigned lds;
};

template <int Slot, int Half, int Stride>
__device__ __forceinline__ void load(Panel p, int k) {
    int tid = threadIdx.x;
    int group = p.tile * 16 + Half * 8 + ((tid & 63) >> 3);
    int index = (tid >> 2) & 1;
    static_assert(Stride >= BufferStride);
    int offset = (group * 16 + (tid >> 6) * 2) * Stride
               + index * (Stride - BufferStride) + (tid & 3) * 8;
    unsigned addr = p.lds + Slot * StageBytes + Half * (StageBytes / 2);
    auto dst = reinterpret_cast<__attribute__((address_space(3))) int *>(uintptr_t(addr));
    __builtin_amdgcn_struct_buffer_load_async_lds(
        p.resource, dst, 16, unsigned(group < (p.rows >> 4) ? index : p.resource.z),
        offset * sizeof(bfloat16_t), k * BlockK * sizeof(bfloat16_t), 0, 0);
}

template <int Slot, int Group>
__device__ __forceinline__ void read_pair(Fragments& f, const bfloat16_t* lds) {
    constexpr bool is_a = Group < 2;
    constexpr int start = (is_a ? Group : Group - 2) * 2;
    constexpr int base = (Slot + (is_a ? 0 : 2)) * Tile * BlockK;
    int t = threadIdx.x;
    int partition = is_a ? ((t >> 7) & 1) : (t >> 8);
    int lane = ((t & 2) + ((t & 63) >> 4));
    int shift = (is_a ? ((t >> 6) & 1) * 8 : 0) + (lane >> 2) + (t & 1);
    int offset = base + partition * 4096 + ((t & 15) >> 1) * 512 + (lane & 3) * 8;
    auto dst = reinterpret_cast<uint4*>(is_a ? f.a : f.b);
    #pragma unroll
    for (int i = start; i < start + 2; ++i) {
        int pos = offset + ((2 * i + shift) & 15) * BlockK;
        dst[i] = *reinterpret_cast<const uint4*>(lds + pos);
    }
}

template <int Begin, int End>
__device__ __forceinline__ void mma(float32x4* c, const Fragments& f) {
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int i = Begin; i < End; ++i) {
        int a = 2 * ((i % 32) / 8) + i / 32;
        int b = 2 * (i % 8) + i / 32;
        c[i % 32] = __builtin_hcu_mmac_f32_16x16x16_bf16(f.b[b], f.a[a], c[i % 32]);
    }
    __builtin_amdgcn_sched_barrier(0);
}

template <int K, int Lda, int Slot, bool Drain = false>
__device__ __forceinline__ void step(float32x4* c, Fragments* f, const bfloat16_t* lds,
                                     Panel a, Panel b, int k) {
    constexpr int Next = 1 - Slot;
    if constexpr (!Drain) {
        __builtin_amdgcn_sched_barrier(0);
        load<Slot, 0, K>(b, k);
        mma<0, 7>(c, f[Slot]);
        load<Slot, 0, Lda>(a, k);
        mma<7, 14>(c, f[Slot]);
        load<Slot, 1, K>(b, k);
        mma<14, 20>(c, f[Slot]);
        load<Slot, 1, Lda>(a, k);
        tl::cp_async_commit();
        __builtin_amdgcn_sched_barrier(0);
    } else {
        mma<0, 20>(c, f[Slot]);
    }
    __builtin_amdgcn_s_waitcnt(Drain ? WaitAllLoads : WaitFourLoads);
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_sched_barrier(0);
    read_pair<Next, 0>(f[Next], lds);
    mma<20, 25>(c, f[Slot]);
    read_pair<Next, 1>(f[Next], lds);
    mma<25, 30>(c, f[Slot]);
    read_pair<Next, 2>(f[Next], lds);
    mma<30, 35>(c, f[Slot]);
    read_pair<Next, 3>(f[Next], lds);
    mma<35, 40>(c, f[Slot]);
    read_pair<Next, 4>(f[Next], lds);
    mma<40, 45>(c, f[Slot]);
    read_pair<Next, 5>(f[Next], lds);
    mma<45, 64>(c, f[Slot]);
    __builtin_amdgcn_s_waitcnt(WaitLds);
    __builtin_amdgcn_s_barrier();
}

template <int K, int Lda, int Slot>
__device__ __forceinline__ void preload(Panel a, Panel b) {
    load<Slot, 0, Lda>(a, Slot);
    load<Slot, 1, Lda>(a, Slot);
    load<Slot, 0, K>(b, Slot);
    load<Slot, 1, K>(b, Slot);
    tl::cp_async_commit();
}

template <int N, int K, int Lda = K, int TailPanel = 0, bool Notify = false>
__device__ __forceinline__ void gemm(
    const bfloat16_t* __restrict__ x, const bfloat16_t* __restrict__ w,
    bfloat16_t* __restrict__ y, int rows, unsigned* ready = nullptr) {
    static_assert(N % Tile == 0 && K % (2 * BlockK) == 0 && Lda >= K);
    constexpr int Stages = K / BlockK;
    extern __shared__ __align__(1024) bfloat16_t lds[];
    dim3 tile = tl::rasterization2DRow<Notify ? 4 : 5>();
    if constexpr (TailPanel != 0) {
        if (rows & 15)
            tile = tl::rasterization2DRow<TailPanel>();
    }
    int tid = threadIdx.x;
    unsigned wave = __builtin_amdgcn_readfirstlane(unsigned(tid)) >> 6;
    unsigned base = wave * 1024u | ((wave & 1u) << 17);
    Panel a{tl::make_wave_buffer_resource<BufferStrideBits>(x, 0xfffffffcu), int(tile.y), rows, base};
    int lane_row = (tid >> 6) * 2 + ((tid >> 2) & 1);
    a.rows += 15 - lane_row;
    Panel b{tl::make_wave_buffer_resource<BufferStrideBits>(w, 0xfffffffcu), int(tile.x), N, base + 2 * StageBytes};
    float32x4 c[32] = {};
    Fragments f[2];
    preload<K, Lda, 0>(a, b);
    preload<K, Lda, 1>(a, b);
    __builtin_amdgcn_s_waitcnt(WaitFourLoads);
    __builtin_amdgcn_s_barrier();
    read_pair<0, 0>(f[0], lds);
    read_pair<0, 1>(f[0], lds);
    read_pair<0, 2>(f[0], lds);
    read_pair<0, 3>(f[0], lds);
    read_pair<0, 4>(f[0], lds);
    read_pair<0, 5>(f[0], lds);
    __builtin_amdgcn_s_waitcnt(WaitLds);
    __builtin_amdgcn_s_barrier();
    for (int k = 2; k < Stages; k += 2) {
        step<K, Lda, 0>(c, f, lds, a, b, k);
        step<K, Lda, 1>(c, f, lds, a, b, k + 1);
    }
    step<K, Lda, 0, true>(c, f, lds, a, b, 0);
    mma<0, 64>(c, f[1]);

    const auto dst = tl::make_wave_buffer_resource(y, unsigned(rows) * N * sizeof(bfloat16_t));
    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        int group = tile.y * 16 + ((tid >> 6) & 3) * 4 + (i >> 5);
        int row = group * 16 + (i & 3) * 4 + ((tid & 63) >> 4);
        int col = tile.x * Tile + (tid >> 8) * 128 + ((i & 31) >> 2) * 16 + (tid & 15);
        auto value = tl::bit_cast<tl::thread_buffer<unsigned short, 1>>(bfloat16_t(c[i / 4][i & 3]));
        tl::hcu_buffer_store_impl<unsigned short, 1>(
            value, dst, (row * N + col) * sizeof(bfloat16_t), 0);
    }
    if constexpr (Notify) {
        __threadfence();
        __syncthreads();
        if (!tid)
            __hip_atomic_fetch_add(ready + tile.y * 16, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    }
}
}

extern "C" __global__ void __launch_bounds__(512) minimax_h3_qkv(
    const bfloat16_t* x, const bfloat16_t* w, bfloat16_t* y, int rows) {
    gemm<10752, 5376>(x, w, y, rows);
}

extern "C" __global__ void __launch_bounds__(512) minimax_h3_fc1(
    const bfloat16_t* x, const bfloat16_t* w, bfloat16_t* y, int rows) {
    gemm<14336, 5376>(x, w, y, rows);
}

extern "C" __global__ void __launch_bounds__(512) minimax_h3_fc2(
    const bfloat16_t* x, const bfloat16_t* w, bfloat16_t* y, int rows) {
    gemm<5376, 7168>(x, w, y, rows);
}

extern "C" __global__ void __launch_bounds__(512) minimax_h3_fc2_strided(
    const bfloat16_t* x, const bfloat16_t* w, bfloat16_t* y, int rows) {
    gemm<5376, 7168, 14336>(x, w, y, rows);
}

extern "C" __global__ void __launch_bounds__(512) minimax_h3_fc1_single(
    const bfloat16_t* x, const bfloat16_t* w, bfloat16_t* y, int rows) {
    gemm<28672, 5376, 5376, 7>(x, w, y, rows);
}

extern "C" __global__ void __launch_bounds__(512) minimax_h3_qkv_single(
    const bfloat16_t* x, const bfloat16_t* w, bfloat16_t* y, int rows) {
    gemm<21504, 5376, 5376, 7>(x, w, y, rows);
}

extern "C" __global__ void __launch_bounds__(512) minimax_h3_fc2_single(
    const bfloat16_t* x, const bfloat16_t* w, bfloat16_t* y, int rows) {
    gemm<5376, 14336, 14336, 3>(x, w, y, rows);
}

extern "C" __global__ void __launch_bounds__(512) minimax_h3_fc2_single_strided(
    const bfloat16_t* x, const bfloat16_t* w, bfloat16_t* y, int rows) {
    gemm<5376, 14336, 28672, 3>(x, w, y, rows);
}

extern "C" __global__ void __launch_bounds__(512) minimax_h3_qkv_ready(
    const bfloat16_t* x, const bfloat16_t* w, bfloat16_t* y, int rows, unsigned* ready) {
    gemm<10752, 5376, 5376, 0, true>(x, w, y, rows, ready);
}
