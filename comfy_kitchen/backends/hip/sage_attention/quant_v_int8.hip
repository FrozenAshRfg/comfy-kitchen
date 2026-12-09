// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Fused V to signed INT8 with a per-channel scale, transposed to
// [B * H * D, padded_N] so the attention kernel reads a V fragment as a
// contiguous run of keys along one channel row.
//
// The CUDA backend permutes each group of 16 keys here to match what ldmatrix
// hands its MMA. RDNA needs no permutation: the probability fragment and the V
// fragment both index keys in natural order (see int8_attn.h), so keys are
// written where they belong and the tail is zero filled.
//
// Two shapes are shipped. The decode/paged path keeps one block per (b, h, 8
// channels): it only touches page_size keys and its output rows are page-sized
// slices. The prefill path uses quant_v_fused_kernel, one block per (b, h).
//
// The old prefill shape walked N with eight channels per block, so a warp's 32
// keys sat 32 rows apart and every 16-byte load pulled a 32-byte sector to use
// half of it. That read pattern measured 240 GB/s against a 569 GB/s memcpy
// peak; the fused shape reaches 541 GB/s by covering a whole row per warp. The
// transposed write cannot change - the attention kernel reads V as one
// contiguous run of keys along a channel row - so it goes through LDS instead.
#include <hip/hip_runtime.h>

#include <cstdlib>
#include <stdexcept>
#include <string>

#include "sage_common.h"

namespace comfy::hip_backend::sage {

constexpr float kE4M3Max = 448.0f;

// e4m3 rounding through the native converter; the low byte carries the result.
__forceinline__ __device__ int8_t float_to_e4m3(float x) {
    return static_cast<int8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(x, 0.0f, 0u, false));
}

namespace {

constexpr int kDTile = 8;

// Eight adjacent channels: 32 bytes for fp32, 16 for the 16-bit types.
template <typename T>
__forceinline__ __device__ void load8(const T* p, float* out) {
    if constexpr (std::is_same_v<T, float>) {
        const float4 lo = *reinterpret_cast<const float4*>(p);
        const float4 hi = *reinterpret_cast<const float4*>(p + 4);
        out[0] = lo.x;
        out[1] = lo.y;
        out[2] = lo.z;
        out[3] = lo.w;
        out[4] = hi.x;
        out[5] = hi.y;
        out[6] = hi.z;
        out[7] = hi.w;
    } else {
        const uint4 raw = *reinterpret_cast<const uint4*>(p);
        const T* vals = reinterpret_cast<const T*>(&raw);
#pragma unroll
        for (int i = 0; i < kDTile; ++i) out[i] = to_float(vals[i]);
    }
}

template <typename T, int Threads, bool Paged = false, int StoreMode = 0>
__global__ __launch_bounds__(Threads) void quant_v_int8_kernel(
    const T* __restrict__ v, int8_t* __restrict__ out, float* __restrict__ scale_out, int N,
    int padded_N, int H, int D, int64_t stride_b, int64_t stride_h, int64_t stride_n,
    int pages = 0, const int64_t* position = nullptr, bool initialize = false) {

    constexpr int kWaves = Threads / 32;

    const int d_tiles = D / kDTile;
    const int d_tile = blockIdx.x % d_tiles;
    const int bh = blockIdx.x / d_tiles;
    const int h = bh % H;
    const int b = bh / H;
    const int d0 = d_tile * kDTile;

    if constexpr (Paged) {
        const int length = static_cast<int>(position[0]);
        const int page = initialize ? blockIdx.y : max(0, (length - 1) / padded_N - 1) + blockIdx.y;
        if (page >= pages || page * padded_N >= length) return;
        N = min(padded_N, length - page * padded_N);
        const int source_row = initialize ? page * padded_N : page * padded_N % (stride_h / stride_n);
        v += static_cast<int64_t>(source_row) * stride_n;
        const int64_t offset = (static_cast<int64_t>(b) * (pages - 1) + page) * H * D;
        out += offset * padded_N;
        scale_out += offset;
    }
    const T* base = v + static_cast<int64_t>(b) * stride_b + static_cast<int64_t>(h) * stride_h +
                    d0;

    float mx[kDTile];
#pragma unroll
    for (int i = 0; i < kDTile; ++i) mx[i] = 0.0f;

    // Four independent loads per iteration so the memory system has something to
    // overlap; this block is the only one touching these channels.
    int n = threadIdx.x;
    const int n_body = N - 3 * Threads;
    for (; n < n_body; n += 4 * Threads) {
        float t0[kDTile], t1[kDTile], t2[kDTile], t3[kDTile];
        load8<T>(base + static_cast<int64_t>(n) * stride_n, t0);
        load8<T>(base + static_cast<int64_t>(n + Threads) * stride_n, t1);
        load8<T>(base + static_cast<int64_t>(n + 2 * Threads) * stride_n, t2);
        load8<T>(base + static_cast<int64_t>(n + 3 * Threads) * stride_n, t3);
#pragma unroll
        for (int i = 0; i < kDTile; ++i) {
            mx[i] = fmaxf(mx[i], fmaxf(fmaxf(fabsf(t0[i]), fabsf(t1[i])),
                                       fmaxf(fabsf(t2[i]), fabsf(t3[i]))));
        }
    }
    for (; n < N; n += Threads) {
        float t[kDTile];
        load8<T>(base + static_cast<int64_t>(n) * stride_n, t);
#pragma unroll
        for (int i = 0; i < kDTile; ++i) mx[i] = fmaxf(mx[i], fabsf(t[i]));
    }

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;

#pragma unroll
    for (int i = 0; i < kDTile; ++i) mx[i] = row_reduce_fmax<32>(mx[i]);

    __shared__ float wave_max[kDTile][kWaves];
    __shared__ float inv_scale_shared[kDTile];
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < kDTile; ++i) wave_max[i][wave] = mx[i];
    }
    __barrier(__CLK_LOCAL_MEM_FENCE);

    if (threadIdx.x < kDTile) {
        float val = 0.0f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) val = fmaxf(val, wave_max[threadIdx.x][w]);
        const float sc = fmaxf(val * (1.0f / kInt8Max), 1e-12f);
        scale_out[(static_cast<int64_t>(b) * H + h) * D + d0 + threadIdx.x] = sc;
        inv_scale_shared[threadIdx.x] = 1.0f / sc;
    }
    __barrier(__CLK_LOCAL_MEM_FENCE);

    float inv_scale[kDTile];
#pragma unroll
    for (int i = 0; i < kDTile; ++i) inv_scale[i] = inv_scale_shared[i];

    const int64_t out_row = (static_cast<int64_t>(b) * H + h) * D + d0;

    if constexpr (StoreMode == 1 && Threads == 512) {
        constexpr int kChunk = 2 * Threads;
        __shared__ __attribute__((aligned(16))) int8_t smem_out[kDTile][kChunk];
        const int full_end = (N / kChunk) * kChunk;
        for (int src = full_end + static_cast<int>(threadIdx.x); src < N; src += Threads) {
            float t[kDTile];
            load8<T>(base + static_cast<int64_t>(src) * stride_n, t);
#pragma unroll
            for (int i = 0; i < kDTile; ++i) {
                out[(out_row + i) * padded_N + src] = float_to_int8_rn(t[i] * inv_scale[i]);
            }
        }
        for (int src = N + static_cast<int>(threadIdx.x); src < padded_N; src += Threads) {
#pragma unroll
            for (int i = 0; i < kDTile; ++i) out[(out_row + i) * padded_N + src] = 0;
        }
        const int ch = static_cast<int>(threadIdx.x) >> 6;
        const int col16 = static_cast<int>(threadIdx.x) & 63;
        for (int base_n = full_end - kChunk; base_n >= 0; base_n -= kChunk) {
            float t0[kDTile], t1[kDTile];
            load8<T>(base + static_cast<int64_t>(base_n + threadIdx.x) * stride_n, t0);
            load8<T>(base + static_cast<int64_t>(base_n + Threads + threadIdx.x) * stride_n, t1);
#pragma unroll
            for (int i = 0; i < kDTile; ++i) {
                smem_out[i][threadIdx.x] = float_to_int8_rn(t0[i] * inv_scale[i]);
                smem_out[i][Threads + threadIdx.x] = float_to_int8_rn(t1[i] * inv_scale[i]);
            }
            __barrier(__CLK_LOCAL_MEM_FENCE);
            *reinterpret_cast<uint4*>(out + (out_row + ch) * padded_N + base_n + col16 * 16) =
                *reinterpret_cast<const uint4*>(&smem_out[ch][col16 * 16]);
            if (base_n > 0) __barrier(__CLK_LOCAL_MEM_FENCE);
        }
        return;
    }

    // Descending so the tail of pass 1 is still in L2 when pass 2 starts.
    for (int src = N - 1 - static_cast<int>(threadIdx.x); src >= 0; src -= Threads) {
        float t[kDTile];
        load8<T>(base + static_cast<int64_t>(src) * stride_n, t);
#pragma unroll
        for (int i = 0; i < kDTile; ++i) {
            out[(out_row + i) * padded_N + src] = float_to_int8_rn(t[i] * inv_scale[i]);
        }
    }

    // The attention kernel reads whole CTA_K tiles, so the padding has to be a
    // real zero rather than whatever the allocator left behind.
    for (int src = N + static_cast<int>(threadIdx.x); src < padded_N; src += Threads) {
#pragma unroll
        for (int i = 0; i < kDTile; ++i) out[(out_row + i) * padded_N + src] = 0;
    }
}

// ---------------------------------------------------------------------------
// Prefill form: one block per (b, h), whole head_dim row per warp.
//
// A lane owns kDTile adjacent channels, so kCh / kDTile lanes cover a row and a
// warp load is (32 / kChDisLanes) contiguous rows. Both passes live in the same
// block: the per-channel scale needs all of N, and with one block per head there
// is no cross-block partial maximum to stage, hence no scratch and no second
// launch.
//
// kCh is the head dim at compile time because it sets the lane/row mapping.
// ---------------------------------------------------------------------------
constexpr int kFusedThreads = 256;
constexpr int kFusedTileK = 128;
// 16-byte aligned rows with an 8-way bank spread: stride/4 mod 32 must not
// repeat over the eight channels one lane writes.
constexpr int kFusedLdsStride = (kFusedTileK + 16 + 15) / 16 * 16;
// Below this many blocks the fused grid would leave part of the part idle while
// the eight-channel form keeps D / 8 times as many blocks to spread over.
constexpr int kFusedMinBlocks = 28;

template <typename T, int kCh, bool Fp8 = false>
__global__ __launch_bounds__(kFusedThreads) void quant_v_fused_kernel(
    const T* __restrict__ v, int8_t* __restrict__ out, float* __restrict__ scale_out, int N,
    int padded_N, int H, int64_t stride_b, int64_t stride_h, int64_t stride_n) {
    constexpr int kWaves = kFusedThreads / 32;
    constexpr int kLanesPerRow = kCh / kDTile;
    constexpr int kRowsPerWarp = 32 / kLanesPerRow;
    constexpr int kRowsPerIter = kWaves * kRowsPerWarp;
    constexpr int kThreadsPerCh = kFusedThreads / kCh;
    constexpr int kWriteLen = kFusedTileK / kThreadsPerCh;

    static_assert(kLanesPerRow * kDTile == kCh, "lane must cover the row exactly");
    static_assert(32 % kLanesPerRow == 0, "a warp spans whole rows");
    static_assert(kFusedThreads % kCh == 0, "channels split evenly over the CTA");
    static_assert(kWriteLen % 16 == 0, "the transposed store is 16 bytes at a time");

    const int bh = blockIdx.x;
    const int h = bh % H;
    const int b = bh / H;

    const int lane = threadIdx.x & 31;
    const int c0 = (lane % kLanesPerRow) * kDTile;
    const int row0 = (threadIdx.x >> 5) * kRowsPerWarp + lane / kLanesPerRow;

    const T* base = v + static_cast<int64_t>(b) * stride_b + static_cast<int64_t>(h) * stride_h +
                    c0;
    int8_t* out_base = out + static_cast<int64_t>(bh) * kCh * padded_N;

    // The partial maxima die at the first barrier, so they share the space the
    // transposed tile needs afterwards.
    __shared__ union Scratch {
        float partial[kRowsPerIter][kCh];
        int8_t tile[kCh][kFusedLdsStride];
    } scratch;
    __shared__ float inv_scale_shared[kCh];

    float mx[kDTile];
#pragma unroll
    for (int i = 0; i < kDTile; ++i) mx[i] = 0.0f;
    for (int n = row0; n < N; n += kRowsPerIter) {
        float t[kDTile];
        load8<T>(base + static_cast<int64_t>(n) * stride_n, t);
#pragma unroll
        for (int i = 0; i < kDTile; ++i) mx[i] = fmaxf(mx[i], fabsf(t[i]));
    }
#pragma unroll
    for (int i = 0; i < kDTile; ++i) scratch.partial[row0][c0 + i] = mx[i];
    __syncthreads();

    if (threadIdx.x < kCh) {
        float val = 0.0f;
#pragma unroll
        for (int r = 0; r < kRowsPerIter; ++r) val = fmaxf(val, scratch.partial[r][threadIdx.x]);
        const float sc = fmaxf(val * (1.0f / (Fp8 ? kE4M3Max : kInt8Max)), 1e-12f);
        scale_out[static_cast<int64_t>(bh) * kCh + threadIdx.x] = sc;
        inv_scale_shared[threadIdx.x] = 1.0f / sc;
    }
    __syncthreads();

    float inv[kDTile];
#pragma unroll
    for (int i = 0; i < kDTile; ++i) inv[i] = inv_scale_shared[c0 + i];

    // Scattered single-byte writes into LDS, then whole channel rows out: the
    // transpose is paid once here instead of in DRAM sector granularity.
    for (int kt = 0; kt < N; kt += kFusedTileK) {
        const int kk = min(kFusedTileK, N - kt);
        // padded_N is a multiple of 64 by construction while this tile is 128
        // wide, so the last tile can reach past the row.
        const int writable = min(kFusedTileK, padded_N - kt);
        for (int r = row0; r < kFusedTileK; r += kRowsPerIter) {
            if (r < kk) {
                float t[kDTile];
                load8<T>(base + static_cast<int64_t>(kt + r) * stride_n, t);
#pragma unroll
                for (int i = 0; i < kDTile; ++i)
                    scratch.tile[c0 + i][r] =
                        Fp8 ? float_to_e4m3(t[i] * inv[i]) : float_to_int8_rn(t[i] * inv[i]);
            } else {
#pragma unroll
                for (int i = 0; i < kDTile; ++i) scratch.tile[c0 + i][r] = 0;
            }
        }
        __syncthreads();
        {
            const int c = threadIdx.x / kThreadsPerCh;
            const int part = threadIdx.x % kThreadsPerCh;
            const int8_t* src = &scratch.tile[c][part * kWriteLen];
            int8_t* dst = out_base + static_cast<int64_t>(c) * padded_N + kt + part * kWriteLen;
#pragma unroll
            for (int o = 0; o < kWriteLen; o += 16) {
                if (part * kWriteLen + o < writable)
                    *reinterpret_cast<uint4*>(dst + o) =
                        *reinterpret_cast<const uint4*>(src + o);
            }
        }
        __syncthreads();
    }

    // The attention kernel reads whole CTA_K tiles, so the padding has to be a
    // real zero rather than whatever the allocator left behind.
    for (int c = threadIdx.x; c < kCh; c += kFusedThreads) {
        int8_t* dst = out_base + static_cast<int64_t>(c) * padded_N + N;
        for (int n = N; n < padded_N; ++n) dst[n - N] = 0;
    }
}

// Returns false when the fused shape does not apply and the caller has to use
// quant_v_int8_kernel.
template <typename T, bool Fp8 = false>
bool launch_fused_typed(const void* v, void* out, void* scale, int B, int H, int N, int D,
                        int padded_N, int64_t stride_b, int64_t stride_h, int64_t stride_n,
                        hipStream_t stream) {
    // The store is 16 bytes at a time from a row start of c * padded_N.
    if (padded_N % 16 != 0 || B * H < kFusedMinBlocks || N <= 0) return false;
    const auto* vv = static_cast<const T*>(v);
    auto* oo = static_cast<int8_t*>(out);
    auto* ss = static_cast<float*>(scale);
    const int blocks = B * H;
    switch (D) {
        case 64:
            quant_v_fused_kernel<T, 64, Fp8><<<blocks, kFusedThreads, 0, stream>>>(
                vv, oo, ss, N, padded_N, H, stride_b, stride_h, stride_n);
            return true;
        case 128:
            quant_v_fused_kernel<T, 128, Fp8><<<blocks, kFusedThreads, 0, stream>>>(
                vv, oo, ss, N, padded_N, H, stride_b, stride_h, stride_n);
            return true;
        case 256:
            quant_v_fused_kernel<T, 256, Fp8><<<blocks, kFusedThreads, 0, stream>>>(
                vv, oo, ss, N, padded_N, H, stride_b, stride_h, stride_n);
            return true;
        default:
            return false;
    }
}

template <typename T>
void launch_typed(const void* v, void* out, void* scale, int B, int H, int N, int D, int padded_N,
                  int64_t stride_b, int64_t stride_h, int64_t stride_n, hipStream_t stream) {
    if (launch_fused_typed<T>(v, out, scale, B, H, N, D, padded_N, stride_b, stride_h, stride_n,
                              stream)) {
        return;
    }
    const int blocks = B * H * (D / kDTile);
    if (N <= 256) {
        quant_v_int8_kernel<T, 128><<<blocks, 128, 0, stream>>>(
            static_cast<const T*>(v), static_cast<int8_t*>(out), static_cast<float*>(scale), N,
            padded_N, H, D, stride_b, stride_h, stride_n);
    } else {
        // Coalesced 16-byte LDS transpose store wins 6-11% (bit-exact) when V fits in L2 (<= 48 MiB).
        const int64_t v_bytes = static_cast<int64_t>(B) * H * N * D * static_cast<int64_t>(sizeof(T));
        if (padded_N % 16 == 0 && reinterpret_cast<uintptr_t>(out) % 16 == 0 &&
            v_bytes <= 48ll * 1024 * 1024) {
            quant_v_int8_kernel<T, 512, false, 1><<<blocks, 512, 0, stream>>>(
                static_cast<const T*>(v), static_cast<int8_t*>(out), static_cast<float*>(scale), N,
                padded_N, H, D, stride_b, stride_h, stride_n);
        } else {
            quant_v_int8_kernel<T, 512><<<blocks, 512, 0, stream>>>(
                static_cast<const T*>(v), static_cast<int8_t*>(out), static_cast<float*>(scale), N,
                padded_N, H, D, stride_b, stride_h, stride_n);
        }
    }
}

}  // namespace
}  // namespace comfy::hip_backend::sage

using namespace comfy::hip_backend::sage;

// e4m3 V for the FP8 PV kernel: same buffer and layout, only the rounding and
// the per-channel scale (absmax / 448) change. Only the fused prefill shape is
// instantiated; the caller keeps V INT8 where that shape does not apply.
extern "C" void launch_sage_quant_v_fp8(const void* v, void* out, void* scale, int B, int H,
                                        int N, int D, int padded_N, int64_t stride_b,
                                        int64_t stride_h, int64_t stride_n,
                                        int input_dtype_code, hipStream_t stream) {
    bool launched = false;
    if (input_dtype_code == 2) {
        launched = comfy::hip_backend::sage::launch_fused_typed<__bf16, true>(
            v, out, scale, B, H, N, D, padded_N, stride_b, stride_h, stride_n, stream);
    } else if (input_dtype_code == 1) {
        launched = comfy::hip_backend::sage::launch_fused_typed<__half, true>(
            v, out, scale, B, H, N, D, padded_N, stride_b, stride_h, stride_n, stream);
    } else {
        launched = comfy::hip_backend::sage::launch_fused_typed<float, true>(
            v, out, scale, B, H, N, D, padded_N, stride_b, stride_h, stride_n, stream);
    }
    if (!launched) {
        throw std::runtime_error(
            "sage fp8 attention: the e4m3 V quantizer needs the fused prefill shape");
    }
}

extern "C" void launch_sage_quant_v_int8(const void* v, void* out, void* scale, int B, int H,
                                         int N, int D, int padded_N, int64_t stride_b,
                                         int64_t stride_h, int64_t stride_n, int input_dtype_code,
                                         hipStream_t stream) {
    // The kernel loads V 16 bytes at a time, so the base pointer and every row
    // offset it can form have to be 16-byte aligned. An extent of one forms no
    // offset, and PyTorch rewrites such a stride to 1 on the way through DLPack
    // (ATen/DLConvertor.cpp, gh-83069), so policing it would reject a tensor the
    // caller has no way to hand over differently.
    const size_t element_size = input_dtype_code == 0 ? sizeof(float) : sizeof(__half);
    const auto stride_ok = [element_size](int64_t stride, int extent) {
        return extent < 2 || (static_cast<size_t>(stride) * element_size) % 16 == 0;
    };
    if (reinterpret_cast<uintptr_t>(v) % 16 != 0 || !stride_ok(stride_b, B) ||
        !stride_ok(stride_h, H) || !stride_ok(stride_n, N)) {
        throw std::runtime_error(
            "sage int8 attention: V base pointer and B/H/N strides must be 16-byte aligned");
    }
    if (D <= 0 || D % kDTile != 0) {
        throw std::runtime_error(
            "sage int8 attention: head_dim must be a positive multiple of 8");
    }
    // Rows are padded_N wide and the quantize pass writes columns up to N, so a
    // short pad would run every row past its end.
    if (N < 0 || padded_N < N) {
        throw std::runtime_error(
            "sage int8 attention: padded key length must be at least the key length");
    }

    switch (input_dtype_code) {
        case 0:
            launch_typed<float>(v, out, scale, B, H, N, D, padded_N, stride_b, stride_h, stride_n,
                                stream);
            break;
        case 1:
            launch_typed<__half>(v, out, scale, B, H, N, D, padded_N, stride_b, stride_h, stride_n,
                                 stream);
            break;
        case 2:
            launch_typed<__bf16>(v, out, scale, B, H, N, D, padded_N, stride_b, stride_h, stride_n,
                                 stream);
            break;
        default:
            throw std::runtime_error(
                "sage int8 attention: input dtype must be fp32, fp16 or bf16");
    }

    const hipError_t error = hipGetLastError();
    if (error != hipSuccess) {
        throw std::runtime_error(std::string("sage int8 V quantize kernel launch failed: ") +
                                 hipGetErrorString(error));
    }
}

extern "C" void launch_int8_decode_quant_v(
    const void* v, int8_t* out, float* scales, const int64_t* position,
    int B, int H, int capacity, int pages, int page_size, bool initialize, hipStream_t stream) {
    quant_v_int8_kernel<__bf16, 128, true><<<dim3(B * H * 32, initialize ? pages : 2), 128, 0, stream>>>(
        static_cast<const __bf16*>(v), out, scales, page_size, page_size, H, 256,
        static_cast<int64_t>(H) * capacity * 256, static_cast<int64_t>(capacity) * 256, 256,
        pages, position, initialize);
}
