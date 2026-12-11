// CUDA kernels for the detect CNN (src/gpu.rs). Compiled to src/kernels.ptx by scripts/build-ptx.sh.
#define HID 16
#define RD 20
__device__ __forceinline__ float tanh_fast(float a) {
    float x = fminf(fmaxf(a, -7.905311f), 7.905311f);
    float x2 = x * x;
    float p = x2 * -2.7607685e-16f + 2.0001879e-13f;
    p = x2 * p + -8.6046715e-11f;
    p = x2 * p + 5.122297e-8f;
    p = x2 * p + 1.4857224e-5f;
    p = x2 * p + 6.3726193e-4f;
    p = x2 * p + 4.8935246e-3f;
    p *= x;
    float q = x2 * 1.1982584e-6f + 1.1853471e-4f;
    q = x2 * q + 2.2684346e-3f;
    q = x2 * q + 4.893525e-3f;
    return fabsf(a) < 0.0004f ? a : p / q;
}
__device__ __forceinline__ float sigm(float x) { return 0.5f * tanh_fast(0.5f * x) + 0.5f; }

#define NP 2544
extern "C" __global__ void gru_embed(const float* __restrict__ sig, const int* __restrict__ core, const int* __restrict__ res,
        const unsigned char* __restrict__ valid, int rows, const float* __restrict__ P, const float* __restrict__ ec,
        const float* __restrict__ er, float* __restrict__ x) {
    __shared__ float s[NP];
    for (int i = threadIdx.x; i < NP; i += blockDim.x) s[i] = P[i];
    __syncthreads();
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float* xo = x + (size_t)r * 64;
    if (!valid[r]) { for (int i = 0; i < 64; i++) xo[i] = 0.f; return; }
    const float *w1 = s, *bi1 = s + 48, *br1 = s + 96, *u1 = s + 144, *w2 = s + 912, *bi2 = s + 1680, *br2 = s + 1728, *u2 = s + 1776;
    float h1[HID], h2[HID], hn[HID];
    #pragma unroll
    for (int i = 0; i < HID; i++) { h1[i] = 0.f; h2[i] = 0.f; }
    for (int t = 0; t < RD; t++) {
        float v = sig[(size_t)r * RD + t];
        if (v == 0.f) continue;  // masked step: both GRUs keep their state
        #pragma unroll
        for (int i = 0; i < HID; i++) {
            float rz = br1[i], rr = br1[HID + i], rh = br1[2 * HID + i];
            #pragma unroll
            for (int j = 0; j < HID; j++) {
                rz += h1[j] * u1[j * 48 + i];
                rr += h1[j] * u1[j * 48 + HID + i];
                rh += h1[j] * u1[j * 48 + 2 * HID + i];
            }
            float z = sigm((v * w1[i] + bi1[i]) + rz);
            float g = sigm((v * w1[HID + i] + bi1[HID + i]) + rr);
            float hh = tanh_fast((v * w1[2 * HID + i] + bi1[2 * HID + i]) + g * rh);
            hn[i] = z * h1[i] + (1.f - z) * hh;
        }
        #pragma unroll
        for (int i = 0; i < HID; i++) h1[i] = hn[i];
        #pragma unroll
        for (int i = 0; i < HID; i++) {
            float xz = bi2[i], xr = bi2[HID + i], xh = bi2[2 * HID + i];
            float rz = br2[i], rr = br2[HID + i], rh = br2[2 * HID + i];
            #pragma unroll
            for (int j = 0; j < HID; j++) {
                xz += h1[j] * w2[j * 48 + i];
                xr += h1[j] * w2[j * 48 + HID + i];
                xh += h1[j] * w2[j * 48 + 2 * HID + i];
                rz += h2[j] * u2[j * 48 + i];
                rr += h2[j] * u2[j * 48 + HID + i];
                rh += h2[j] * u2[j * 48 + 2 * HID + i];
            }
            float z = sigm(xz + rz);
            float g = sigm(xr + rr);
            float hh = tanh_fast(xh + g * rh);
            hn[i] = z * h2[i] + (1.f - z) * hh;
        }
        #pragma unroll
        for (int i = 0; i < HID; i++) h2[i] = hn[i];
    }
    int c = core[r], e = res[r];
    for (int i = 0; i < 32; i++) xo[i] = ec[c * 32 + i];
    for (int i = 0; i < 16; i++) xo[32 + i] = er[e * 16 + i];
    for (int i = 0; i < 16; i++) xo[48 + i] = h2[i];
}

extern "C" __global__ void dwconv(const float* __restrict__ x, const float* __restrict__ dw, float* __restrict__ y, int rows, int c, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * c) return;
    int r = idx / c, ch = idx - r * c, pad = (k - 1) / 2;
    float acc = 0.f;
    for (int j = 0; j < k; j++) {
        int q = r + j - pad;
        if (q >= 0 && q < rows) acc += x[q * c + ch] * dw[j * c + ch];
    }
    y[idx] = acc;
}

extern "C" __global__ void dense_softmax(const float* __restrict__ y, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ out, int rows) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float l0 = b[0], l1 = b[1], l2 = b[2];
    for (int c = 0; c < 64; c++) {
        float v = y[r * 64 + c];
        l0 += v * w[c * 3]; l1 += v * w[c * 3 + 1]; l2 += v * w[c * 3 + 2];
    }
    float m = fmaxf(fmaxf(l0, l1), l2);
    float e0 = expf(l0 - m), e1 = expf(l1 - m), e2 = expf(l2 - m), s = e0 + e1 + e2;
    out[r * 3] = e0 / s; out[r * 3 + 1] = e1 / s; out[r * 3 + 2] = e2 / s;
}

// One launch per convolution over row-major x [rows, K]: y [rows, N] = post(sum over taps j of x[r + j - pad] W[j]) on rows
// holding a position and 0 on gap rows, W [taps, K, N], N a multiple of 64, K a multiple of 16. Each tap's products are
// summed on their own and the taps added in order; post is v = (sum + b) * sc + of, then tanh(v) if act, or
// tanh(res + v) when res is given (the residual add; y may be res). 256 threads, 4x4 outputs each.
#define BM 64
#define BN 64
#define BK 16
extern "C" __global__ void __launch_bounds__(256) conv(const float* __restrict__ x, const float* __restrict__ W, float* y,
        const float* __restrict__ b, const float* __restrict__ sc, const float* __restrict__ of,
        const unsigned char* __restrict__ valid, const float* res, int rows, int N, int K, int taps, int act) {
    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BN];
    int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, pad = (taps - 1) / 2;
    float tot[4][4], acc[4][4];
    for (int t = 0; t < taps; t++) {
        const float* B = W + (size_t)t * K * N;
        int q0 = m0 + t - pad;
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
        for (int k0 = 0; k0 < K; k0 += BK) {
            for (int i = threadIdx.x; i < BM * BK; i += 256) {
                int r = i / BK, c = i % BK, q = q0 + r;
                As[c][r] = q >= 0 && q < rows ? x[(size_t)q * K + k0 + c] : 0.f;
            }
            for (int i = threadIdx.x; i < BK * BN; i += 256) {
                int r = i / BN, c = i % BN;
                Bs[r][c] = B[(size_t)(k0 + r) * N + n0 + c];
            }
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < BK; k++) {
                float a[4], w[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) a[i] = As[k][ty * 4 + i];
                #pragma unroll
                for (int j = 0; j < 4; j++) w[j] = Bs[k][tx * 4 + j];
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    #pragma unroll
                    for (int j = 0; j < 4; j++) acc[i][j] += a[i] * w[j];
            }
            __syncthreads();
        }
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) tot[i][j] = t ? tot[i][j] + acc[i][j] : acc[i][j];
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int r = m0 + ty * 4 + i;
        if (r >= rows) continue;
        size_t o = (size_t)r * N + n0 + tx * 4;
        bool live = valid[r];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int ch = n0 + tx * 4 + j;
            float v = 0.f;
            if (live) {
                v = (tot[i][j] + b[ch]) * sc[ch] + of[ch];
                if (res) v = tanh_fast(res[o + j] + v);
                else if (act) v = tanh_fast(v);
            }
            y[o + j] = v;
        }
    }
}
