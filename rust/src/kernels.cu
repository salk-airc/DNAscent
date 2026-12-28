// CUDA kernels for the detect CNN (src/gpu.rs). Compiled to src/kernels.ptx by scripts/build-ptx.sh.
#define HID 16
#define RD 20

__device__ __forceinline__ float tanh_fast(float a) {
    float x = fminf(fmaxf(a, -7.905311f), 7.905311f);
    float x2 = x * x;
    float p = fmaf(x2, -2.7607685e-16f, 2.0001879e-13f);
    p = fmaf(x2, p, -8.6046715e-11f);
    p = fmaf(x2, p, 5.122297e-8f);
    p = fmaf(x2, p, 1.4857224e-5f);
    p = fmaf(x2, p, 6.3726193e-4f);
    p = fmaf(x2, p, 4.8935246e-3f);
    p *= x;
    float q = fmaf(x2, 1.1982584e-6f, 1.1853471e-4f);
    q = fmaf(x2, q, 2.2684346e-3f);
    q = fmaf(x2, q, 4.893525e-3f);
    return fabsf(a) < 0.0004f ? a : p / q;
}

__device__ __forceinline__ float sigm(float x) {
    return fmaf(0.5f, tanh_fast(0.5f * x), 0.5f);
}

// Two stacked masked GRUs (HID=16) + k-mer embeddings -> 64 features.
// 16 threads (one half-warp) cooperate per row: each lane owns one hidden unit of h1 and h2 (2 registers total),
// exchanging hidden states via __shfl_sync with zero register spills and coalesced reads/writes.
#define NP 2544
#define GRU_ROWS 16
extern "C" __global__ void __launch_bounds__(256) gru_embed(
        const float* __restrict__ sig, const int* __restrict__ core, const int* __restrict__ res,
        const unsigned char* __restrict__ valid, int rows, const float* __restrict__ P,
        const float* __restrict__ ec, const float* __restrict__ er, float* __restrict__ x) {
    __shared__ float s[NP];
    __shared__ float sig_s[GRU_ROWS * RD];
    int tid = threadIdx.x;
    for (int i = tid; i < NP; i += 256) s[i] = P[i];

    int r0 = blockIdx.x * GRU_ROWS;
    int valid_rows = rows - r0;
    if (valid_rows > GRU_ROWS) valid_rows = GRU_ROWS;
    int total_sig = valid_rows > 0 ? valid_rows * RD : 0;
    for (int i = tid; i < total_sig; i += 256) {
        sig_s[i] = sig[(size_t)r0 * RD + i];
    }
    __syncthreads();

    int row_local = tid >> 4;
    int lane = tid & 15;
    int r = r0 + row_local;
    if (r >= rows) return;

    float* xo = x + (size_t)r * 64;
    if (!valid[r]) {
        xo[lane] = 0.f;
        xo[16 + lane] = 0.f;
        xo[32 + lane] = 0.f;
        xo[48 + lane] = 0.f;
        return;
    }

    const float *w1 = s, *bi1 = s + 48, *br1 = s + 96, *u1 = s + 144;
    const float *w2 = s + 912, *bi2 = s + 1680, *br2 = s + 1728, *u2 = s + 1776;
    const float *row_sig = sig_s + row_local * RD;
    unsigned mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

    float h1 = 0.f;
    float h2 = 0.f;
    for (int t = 0; t < RD; t++) {
        float v = row_sig[t];
        if (v == 0.f) continue;  // uniform across all 16 lanes of this row
        float rz = br1[lane];
        float rr = br1[HID + lane];
        float rh = br1[2 * HID + lane];
        #pragma unroll 4
        for (int j = 0; j < HID; j++) {
            float hj = __shfl_sync(mask, h1, j, 16);
            int uo = j * 48 + lane;
            rz = fmaf(hj, u1[uo], rz);
            rr = fmaf(hj, u1[uo + HID], rr);
            rh = fmaf(hj, u1[uo + 2 * HID], rh);
        }
        float z = sigm(fmaf(v, w1[lane], bi1[lane]) + rz);
        float g = sigm(fmaf(v, w1[HID + lane], bi1[HID + lane]) + rr);
        float hh = tanh_fast(fmaf(v, w1[2 * HID + lane], bi1[2 * HID + lane]) + g * rh);
        h1 = fmaf(z, h1, (1.f - z) * hh);

        float xz = bi2[lane];
        float xr = bi2[HID + lane];
        float xh = bi2[2 * HID + lane];
        float rz2 = br2[lane];
        float rr2 = br2[HID + lane];
        float rh2 = br2[2 * HID + lane];
        #pragma unroll 4
        for (int j = 0; j < HID; j++) {
            float xj = __shfl_sync(mask, h1, j, 16);
            float hj = __shfl_sync(mask, h2, j, 16);
            int wo = j * 48 + lane;
            xz = fmaf(xj, w2[wo], xz);
            xr = fmaf(xj, w2[wo + HID], xr);
            xh = fmaf(xj, w2[wo + 2 * HID], xh);
            rz2 = fmaf(hj, u2[wo], rz2);
            rr2 = fmaf(hj, u2[wo + HID], rr2);
            rh2 = fmaf(hj, u2[wo + 2 * HID], rh2);
        }
        float z2 = sigm(xz + rz2);
        float g2 = sigm(xr + rr2);
        float hh2 = tanh_fast(xh + g2 * rh2);
        h2 = fmaf(z2, h2, (1.f - z2) * hh2);
    }

    int c = core[r];
    int e = res[r];
    xo[lane] = ec[c * 32 + lane];
    xo[16 + lane] = ec[c * 32 + 16 + lane];
    xo[32 + lane] = er[e * 16 + lane];
    xo[48 + lane] = h2;
}

extern "C" __global__ void dense_softmax(
        const float* __restrict__ y, const float* __restrict__ w,
        const float* __restrict__ b, float* __restrict__ out, int rows) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float l0 = b[0], l1 = b[1], l2 = b[2];
    const float* yr = y + (size_t)r * 64;
    #pragma unroll 4
    for (int c = 0; c < 64; c++) {
        float v = yr[c];
        l0 = fmaf(v, w[c * 3], l0);
        l1 = fmaf(v, w[c * 3 + 1], l1);
        l2 = fmaf(v, w[c * 3 + 2], l2);
    }
    float m = fmaxf(fmaxf(l0, l1), l2);
    float e0 = expf(l0 - m), e1 = expf(l1 - m), e2 = expf(l2 - m), s = e0 + e1 + e2;
    out[(size_t)r * 3] = e0 / s;
    out[(size_t)r * 3 + 1] = e1 / s;
    out[(size_t)r * 3 + 2] = e2 / s;
}

#define BM 128
#define BN 64
#define BK 16
#define MAX_TAPS 17
#define HALO_M (BM + MAX_TAPS - 1)  // 144

// Shared-memory vectorized 1D depthwise convolution: 64 rows x 64 channels per block, float4 coalesced I/O.
// Used for N >= 128 separable layers so depthwise work runs once per input channel instead of N/64 times.
#define DW_BM 64
#define DW_HALO (DW_BM + MAX_TAPS - 1)  // 80
extern "C" __global__ void __launch_bounds__(256, 4) dwconv_smem(
        const float* __restrict__ x, const float* __restrict__ dw, float* __restrict__ y,
        int rows, int K, int taps) {
    __shared__ float4 Xs[DW_HALO][16];
    __shared__ float4 Dws[MAX_TAPS][16];

    int tid = threadIdx.x;
    int c4 = tid & 15;   // 16 float4s = 64 channels
    int r0 = tid >> 4;   // 0..15
    int m0 = blockIdx.y * DW_BM;
    int k0 = blockIdx.x * 64;
    int pad = (taps - 1) >> 1;
    int halo_rows = DW_BM + taps - 1;

    for (int r = r0; r < halo_rows; r += 16) {
        int q = m0 - pad + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q >= 0 && q < rows) {
            v = *reinterpret_cast<const float4*>(x + (size_t)q * K + k0 + c4 * 4);
        }
        Xs[r][c4] = v;
    }
    for (int t = r0; t < taps; t += 16) {
        Dws[t][c4] = *reinterpret_cast<const float4*>(dw + (size_t)t * K + k0 + c4 * 4);
    }
    __syncthreads();

    #pragma unroll
    for (int p = 0; p < 4; p++) {
        int r = r0 + p * 16;
        int q = m0 + r;
        if (q >= rows) continue;
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
        if (taps == 17) {
            #pragma unroll
            for (int t = 0; t < 17; t++) {
                float4 xv = Xs[r + t][c4];
                float4 wv = Dws[t][c4];
                s.x = fmaf(xv.x, wv.x, s.x);
                s.y = fmaf(xv.y, wv.y, s.y);
                s.z = fmaf(xv.z, wv.z, s.z);
                s.w = fmaf(xv.w, wv.w, s.w);
            }
        } else if (taps == 9) {
            #pragma unroll
            for (int t = 0; t < 9; t++) {
                float4 xv = Xs[r + t][c4];
                float4 wv = Dws[t][c4];
                s.x = fmaf(xv.x, wv.x, s.x);
                s.y = fmaf(xv.y, wv.y, s.y);
                s.z = fmaf(xv.z, wv.z, s.z);
                s.w = fmaf(xv.w, wv.w, s.w);
            }
        } else {
            for (int t = 0; t < taps; t++) {
                float4 xv = Xs[r + t][c4];
                float4 wv = Dws[t][c4];
                s.x = fmaf(xv.x, wv.x, s.x);
                s.y = fmaf(xv.y, wv.y, s.y);
                s.z = fmaf(xv.z, wv.z, s.z);
                s.w = fmaf(xv.w, wv.w, s.w);
            }
        }
        *reinterpret_cast<float4*>(y + (size_t)q * K + k0 + c4 * 4) = s;
    }
}

// Double-buffered 1x1 pointwise GEMM + bias + BN + optional tanh (BM=128, BN=64, BK=16, 8x4 per thread).
// One __syncthreads() per BK=16 tile with global loads of tile k0+16 overlapped with the 512 FMAs of tile k0.
extern "C" __global__ void __launch_bounds__(256, 3) gemm_1x1(
        const float* __restrict__ x, const float* __restrict__ pw, float* __restrict__ y,
        const float* __restrict__ b, const float* __restrict__ sc, const float* __restrict__ of,
        const unsigned char* __restrict__ valid, int rows, int N, int K, int act) {
    __shared__ float As[2][BK][BM];
    __shared__ float Bs[2][BK][BN];

    int tid = threadIdx.x;
    int tx = tid & 15;
    int ty = tid >> 4;
    int m0 = blockIdx.y * BM;
    int n0 = blockIdx.x * BN;

    // Each thread loads two float4s of x (512 float4s = 128 rows x 16 cols) and one float4 of pw (256 float4s = 16 x 64).
    int ar0 = tid >> 2;         // 0..63
    int ar1 = ar0 + 64;         // 64..127
    int ac4 = tid & 3;          // 0..3 -> cols 0,4,8,12
    int ac = ac4 * 4;
    int q0 = m0 + ar0;
    int q1 = m0 + ar1;
    int br = tid >> 4;          // 0..15
    int bc4 = tid & 15;         // 0..15 -> cols 0..60

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;

    // Prologue: load tile 0 into buffer 0
    {
        float4 v0 = (q0 < rows) ? *reinterpret_cast<const float4*>(x + (size_t)q0 * K + ac) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 v1 = (q1 < rows) ? *reinterpret_cast<const float4*>(x + (size_t)q1 * K + ac) : make_float4(0.f, 0.f, 0.f, 0.f);
        As[0][ac][ar0] = v0.x; As[0][ac + 1][ar0] = v0.y; As[0][ac + 2][ar0] = v0.z; As[0][ac + 3][ar0] = v0.w;
        As[0][ac][ar1] = v1.x; As[0][ac + 1][ar1] = v1.y; As[0][ac + 2][ar1] = v1.z; As[0][ac + 3][ar1] = v1.w;
        *reinterpret_cast<float4*>(&Bs[0][br][bc4 * 4]) =
            *reinterpret_cast<const float4*>(pw + (size_t)br * N + n0 + bc4 * 4);
    }
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {
        int cur = (k0 >> 4) & 1;
        int nk = k0 + BK;
        float4 nv0, nv1, nb;
        if (nk < K) {
            nv0 = (q0 < rows) ? *reinterpret_cast<const float4*>(x + (size_t)q0 * K + nk + ac) : make_float4(0.f, 0.f, 0.f, 0.f);
            nv1 = (q1 < rows) ? *reinterpret_cast<const float4*>(x + (size_t)q1 * K + nk + ac) : make_float4(0.f, 0.f, 0.f, 0.f);
            nb = *reinterpret_cast<const float4*>(pw + (size_t)(nk + br) * N + n0 + bc4 * 4);
        }

        #pragma unroll 4
        for (int k = 0; k < BK; k++) {
            float4 a0 = *reinterpret_cast<const float4*>(&As[cur][k][ty * 8]);
            float4 a1 = *reinterpret_cast<const float4*>(&As[cur][k][ty * 8 + 4]);
            float4 w = *reinterpret_cast<const float4*>(&Bs[cur][k][tx * 4]);
            float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                acc[i][0] = fmaf(av[i], w.x, acc[i][0]);
                acc[i][1] = fmaf(av[i], w.y, acc[i][1]);
                acc[i][2] = fmaf(av[i], w.z, acc[i][2]);
                acc[i][3] = fmaf(av[i], w.w, acc[i][3]);
            }
        }

        if (nk < K) {
            int nxt = cur ^ 1;
            As[nxt][ac][ar0] = nv0.x; As[nxt][ac + 1][ar0] = nv0.y; As[nxt][ac + 2][ar0] = nv0.z; As[nxt][ac + 3][ar0] = nv0.w;
            As[nxt][ac][ar1] = nv1.x; As[nxt][ac + 1][ar1] = nv1.y; As[nxt][ac + 2][ar1] = nv1.z; As[nxt][ac + 3][ar1] = nv1.w;
            *reinterpret_cast<float4*>(&Bs[nxt][br][bc4 * 4]) = nb;
            __syncthreads();
        }
    }

    int ch0 = n0 + tx * 4;
    float4 bv = *reinterpret_cast<const float4*>(b + ch0);
    float4 scv = *reinterpret_cast<const float4*>(sc + ch0);
    float4 ofv = *reinterpret_cast<const float4*>(of + ch0);

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r = m0 + ty * 8 + i;
        if (r >= rows) continue;
        float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (valid[r]) {
            float v0 = fmaf(acc[i][0] + bv.x, scv.x, ofv.x);
            float v1 = fmaf(acc[i][1] + bv.y, scv.y, ofv.y);
            float v2 = fmaf(acc[i][2] + bv.z, scv.z, ofv.z);
            float v3 = fmaf(acc[i][3] + bv.w, scv.w, ofv.w);
            if (act) {
                v0 = tanh_fast(v0); v1 = tanh_fast(v1); v2 = tanh_fast(v2); v3 = tanh_fast(v3);
            }
            out4 = make_float4(v0, v1, v2, v3);
        }
        *reinterpret_cast<float4*>(y + (size_t)r * N + ch0) = out4;
    }
}

// Fused depthwise + pointwise 1D separable conv for N == 64 (grid.x == 1, so zero redundant depthwise work).
extern "C" __global__ void __launch_bounds__(256, 3) conv_sep(
        const float* __restrict__ x, const float* __restrict__ dw, const float* __restrict__ pw, float* __restrict__ y,
        const float* __restrict__ b, const float* __restrict__ sc, const float* __restrict__ of,
        const unsigned char* __restrict__ valid, int rows, int N, int K, int taps, int act) {
    __shared__ float Xs[HALO_M][BK];
    __shared__ float Dws[MAX_TAPS][BK];
    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BN];

    int tid = threadIdx.x;
    int tx = tid & 15;
    int ty = tid >> 4;
    int m0 = blockIdx.y * BM;
    int n0 = blockIdx.x * BN;
    int pad = (taps - 1) >> 1;
    int halo_rows = BM + taps - 1;

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        int total_v4 = halo_rows * 4;
        for (int idx = tid; idx < total_v4; idx += 256) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int q = m0 - pad + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q >= 0 && q < rows) {
                v = *reinterpret_cast<const float4*>(x + (size_t)q * K + k0 + c4 * 4);
            }
            *reinterpret_cast<float4*>(&Xs[r][c4 * 4]) = v;
        }
        int dw_v4 = taps * 4;
        for (int idx = tid; idx < dw_v4; idx += 256) {
            int t = idx >> 2;
            int c4 = idx & 3;
            *reinterpret_cast<float4*>(&Dws[t][c4 * 4]) =
                *reinterpret_cast<const float4*>(dw + (size_t)t * K + k0 + c4 * 4);
        }
        {
            int r = tid >> 4;
            int c4 = tid & 15;
            *reinterpret_cast<float4*>(&Bs[r][c4 * 4]) =
                *reinterpret_cast<const float4*>(pw + (size_t)(k0 + r) * N + n0 + c4 * 4);
        }
        __syncthreads();

        if (taps == 5) {
            for (int idx = tid; idx < BM * BK; idx += 256) {
                int r = idx >> 4;
                int c = idx & 15;
                float sum = 0.f;
                #pragma unroll
                for (int t = 0; t < 5; t++) sum = fmaf(Xs[r + t][c], Dws[t][c], sum);
                As[c][r] = sum;
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += 256) {
                int r = idx >> 4;
                int c = idx & 15;
                float sum = 0.f;
                for (int t = 0; t < taps; t++) sum = fmaf(Xs[r + t][c], Dws[t][c], sum);
                As[c][r] = sum;
            }
        }
        __syncthreads();

        #pragma unroll 4
        for (int k = 0; k < BK; k++) {
            float4 a0 = *reinterpret_cast<const float4*>(&As[k][ty * 8]);
            float4 a1 = *reinterpret_cast<const float4*>(&As[k][ty * 8 + 4]);
            float4 w = *reinterpret_cast<const float4*>(&Bs[k][tx * 4]);
            float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                acc[i][0] = fmaf(av[i], w.x, acc[i][0]);
                acc[i][1] = fmaf(av[i], w.y, acc[i][1]);
                acc[i][2] = fmaf(av[i], w.z, acc[i][2]);
                acc[i][3] = fmaf(av[i], w.w, acc[i][3]);
            }
        }
        __syncthreads();
    }

    int ch0 = n0 + tx * 4;
    float4 bv = *reinterpret_cast<const float4*>(b + ch0);
    float4 scv = *reinterpret_cast<const float4*>(sc + ch0);
    float4 ofv = *reinterpret_cast<const float4*>(of + ch0);

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r = m0 + ty * 8 + i;
        if (r >= rows) continue;
        float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (valid[r]) {
            float v0 = fmaf(acc[i][0] + bv.x, scv.x, ofv.x);
            float v1 = fmaf(acc[i][1] + bv.y, scv.y, ofv.y);
            float v2 = fmaf(acc[i][2] + bv.z, scv.z, ofv.z);
            float v3 = fmaf(acc[i][3] + bv.w, scv.w, ofv.w);
            if (act) {
                v0 = tanh_fast(v0); v1 = tanh_fast(v1); v2 = tanh_fast(v2); v3 = tanh_fast(v3);
            }
            out4 = make_float4(v0, v1, v2, v3);
        }
        *reinterpret_cast<float4*>(y + (size_t)r * N + ch0) = out4;
    }
}

// Multi-tap 1D convolution (BM=128, BN=64, BK=16, 8x4 per thread) with double-buffered Bs across taps:
// loads the (BM + taps - 1) x BK halo ONCE per k0 tile and overlaps tap t+1 weight fetch with tap t FMAs (1 barrier/tap).
extern "C" __global__ void __launch_bounds__(256, 3) conv(
        const float* __restrict__ x, const float* __restrict__ W, float* y,
        const float* __restrict__ b, const float* __restrict__ sc, const float* __restrict__ of,
        const unsigned char* __restrict__ valid, const float* res, int rows, int N, int K, int taps, int act) {
    __shared__ float As[BK][HALO_M + 4];
    __shared__ float Bs[2][BK][BN];

    int tid = threadIdx.x;
    int tx = tid & 15;
    int ty = tid >> 4;
    int m0 = blockIdx.y * BM;
    int n0 = blockIdx.x * BN;
    int pad = (taps - 1) >> 1;
    int halo_rows = BM + taps - 1;
    size_t tap_stride = (size_t)K * N;
    int br = tid >> 4;
    int bc4 = tid & 15;

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        int total_v4 = halo_rows * 4;
        for (int idx = tid; idx < total_v4; idx += 256) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int q = m0 - pad + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q >= 0 && q < rows) {
                v = *reinterpret_cast<const float4*>(x + (size_t)q * K + k0 + c4 * 4);
            }
            int c = c4 * 4;
            As[c][r] = v.x;
            As[c + 1][r] = v.y;
            As[c + 2][r] = v.z;
            As[c + 3][r] = v.w;
        }
        *reinterpret_cast<float4*>(&Bs[0][br][bc4 * 4]) =
            *reinterpret_cast<const float4*>(W + (size_t)(k0 + br) * N + n0 + bc4 * 4);
        __syncthreads();

        for (int t = 0; t < taps; t++) {
            int cur = t & 1;
            float4 next_b;
            if (t + 1 < taps) {
                next_b = *reinterpret_cast<const float4*>(
                    W + (size_t)(t + 1) * tap_stride + (size_t)(k0 + br) * N + n0 + bc4 * 4);
            }
            int row_off = t + ty * 8;
            #pragma unroll 4
            for (int k = 0; k < BK; k++) {
                float4 w = *reinterpret_cast<const float4*>(&Bs[cur][k][tx * 4]);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    float a = As[k][row_off + i];
                    acc[i][0] = fmaf(a, w.x, acc[i][0]);
                    acc[i][1] = fmaf(a, w.y, acc[i][1]);
                    acc[i][2] = fmaf(a, w.z, acc[i][2]);
                    acc[i][3] = fmaf(a, w.w, acc[i][3]);
                }
            }
            if (t + 1 < taps) {
                *reinterpret_cast<float4*>(&Bs[cur ^ 1][br][bc4 * 4]) = next_b;
            }
            __syncthreads();
        }
    }

    int ch0 = n0 + tx * 4;
    float4 bv = *reinterpret_cast<const float4*>(b + ch0);
    float4 scv = *reinterpret_cast<const float4*>(sc + ch0);
    float4 ofv = *reinterpret_cast<const float4*>(of + ch0);

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r = m0 + ty * 8 + i;
        if (r >= rows) continue;
        size_t o = (size_t)r * N + ch0;
        float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (valid[r]) {
            float v0 = fmaf(acc[i][0] + bv.x, scv.x, ofv.x);
            float v1 = fmaf(acc[i][1] + bv.y, scv.y, ofv.y);
            float v2 = fmaf(acc[i][2] + bv.z, scv.z, ofv.z);
            float v3 = fmaf(acc[i][3] + bv.w, scv.w, ofv.w);
            if (res) {
                float4 rv = *reinterpret_cast<const float4*>(res + o);
                v0 = tanh_fast(rv.x + v0);
                v1 = tanh_fast(rv.y + v1);
                v2 = tanh_fast(rv.z + v2);
                v3 = tanh_fast(rv.w + v3);
            } else if (act) {
                v0 = tanh_fast(v0);
                v1 = tanh_fast(v1);
                v2 = tanh_fast(v2);
                v3 = tanh_fast(v3);
            }
            out4 = make_float4(v0, v1, v2, v3);
        }
        *reinterpret_cast<float4*>(y + o) = out4;
    }
}
