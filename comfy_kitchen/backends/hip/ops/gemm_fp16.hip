// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// FP16 GEMM on WMMA (v_wmma_f32_16x16x16_f16), gfx11 and gfx12. See mma.h.
//   D[M, N] = A[M, K] @ B[N, K]^T + bias, or resid + rscale * (that) fused.
// The accumulators are fp32, so this is at least as accurate as the fp16-accumulate
// contract fp16_linear promises. Returns false for shapes the caller must serve.
#include "../epilogue.h"
#include "../gemm_wmma.h"


using namespace comfy::hip_backend;

// Small-M path: one wave per output column, all M rows in registers, B read once.
//
// The tiled kernel wastes rows when M is a handful (a 64x64 tile is 7/8 empty at
// M=8), and the vendor GEMM that would otherwise serve those shapes is a
// different order of accuracy and a different launch. Reducing K across the wave
// with 16-byte loads keeps B to a single pass, which is what the shape is
// actually bound by; A is a few hundred KB and stays in cache.
template <typename OutT, int MROWS>
__global__ __launch_bounds__(256) void gemv_fp16_kernel(
    const __half* __restrict__ A, const __half* __restrict__ B, OutT* __restrict__ C,
    int N, int K, int ldc, EpiFp16 epi) {

    const int col = blockIdx.x * blockDim.y + threadIdx.y;
    if (col >= N) return;

    const __half* b = B + static_cast<int64_t>(col) * K;
    float acc[MROWS];
    #pragma unroll
    for (int r = 0; r < MROWS; ++r) acc[r] = 0.0f;

    for (int k = threadIdx.x * 8; k + 7 < K; k += kWave * 8) {
        const uint4 bv = *reinterpret_cast<const uint4*>(b + k);
        const __half* bh = reinterpret_cast<const __half*>(&bv);
        #pragma unroll
        for (int r = 0; r < MROWS; ++r) {
            const uint4 av = *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(r) * K + k);
            const __half* ah = reinterpret_cast<const __half*>(&av);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[r] = fmaf(__half2float(ah[i]), __half2float(bh[i]), acc[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < MROWS; ++r) {
        const float v = wave_reduce_sum(acc[r]);
        if (threadIdx.x == 0) {
            epi.init();
            C[static_cast<int64_t>(r) * ldc + col] = static_cast<OutT>(epi(r, col, v));
        }
    }
}

extern "C" bool launch_fp16_gemm_kernel(
    const void* a, const void* b, void* d, const void* bias, const void* rscale, const void* resid,
    int M, int N, int K, hipStream_t stream) {

    using namespace comfy::hip_backend;

    if (M == 0 || N == 0) {
        return true;  // a zero-dimension grid is hipErrorInvalidConfiguration
    }
    // CUDA's envelope: a zero-K linear is the bias broadcast, and past M=8192 the
    // vendor GEMM is preferred. Shallower than the deep-K boundary CUDA moves to
    // stream-K at, an fp16 tile holds half the K-steps of an 8-bit one and the vendor
    // GEMM is the faster path, so those shapes are declined too.
    EpiFp16 epi{static_cast<const __half*>(bias), static_cast<const __half*>(rscale),
                static_cast<const __half*>(resid), N};

    // Decode-shaped batches first: a handful of rows is all GEMV needs, and the
    // tiled kernel's 64-wide M tile is mostly empty there.
    if (M <= 4 && K % 8 == 0) {
        dim3 block(kWave, 8);
        dim3 grid((N + 7) / 8, 1);
        switch (M) {
            case 1: gemv_fp16_kernel<__half, 1><<<grid, block, 0, stream>>>(
                        static_cast<const __half*>(a), static_cast<const __half*>(b),
                        static_cast<__half*>(d), N, K, N, epi); break;
            case 2: gemv_fp16_kernel<__half, 2><<<grid, block, 0, stream>>>(
                        static_cast<const __half*>(a), static_cast<const __half*>(b),
                        static_cast<__half*>(d), N, K, N, epi); break;
            default: gemv_fp16_kernel<__half, 4><<<grid, block, 0, stream>>>(
                        static_cast<const __half*>(a), static_cast<const __half*>(b),
                        static_cast<__half*>(d), N, K, N, epi); break;
        }
        return true;
    }

    // 4 < M < 2048: the 64-wide M tile is at best level with the vendor GEMM here
    // and up to 1.67x behind at the small end, so decline.
    if (K <= 4096 || K % 8 != 0 || N % 8 != 0 || M > 8192 || M < 2048) {
        return false;
    }
    launch_gemm_wmma<MmaF16, EpiFp16, __half>(
        static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), static_cast<__half*>(d),
        M, N, 2 * K, N, epi, stream);
    return true;
}
