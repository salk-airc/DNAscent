// CUDA kernels for the detect CNN (src/gpu.rs). Compiled to src/kernels.ptx by scripts/build-ptx.sh.
// BatchNorm scale and offset are folded into conv/pointwise weights and biases at model load time.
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
        if (v == 0.f) continue;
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

#define DW_BM 64
#define DW_HALO (DW_BM + MAX_TAPS - 1)  // 80
extern "C" __global__ void __launch_bounds__(256, 4) dwconv_smem(
        const float* __restrict__ x, const float* __restrict__ dw, float* __restrict__ y,
        int rows, int K, int taps) {
    __shared__ float4 Xs[DW_HALO][16];
    __shared__ float4 Dws[MAX_TAPS][16];

    int tid = threadIdx.x;
    int c4 = tid & 15;
    int r0 = tid >> 4;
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
                s.x = fmaf(xv.x, wv.x, s.x); s.y = fmaf(xv.y, wv.y, s.y);
                s.z = fmaf(xv.z, wv.z, s.z); s.w = fmaf(xv.w, wv.w, s.w);
            }
        } else if (taps == 9) {
            #pragma unroll
            for (int t = 0; t < 9; t++) {
                float4 xv = Xs[r + t][c4];
                float4 wv = Dws[t][c4];
                s.x = fmaf(xv.x, wv.x, s.x); s.y = fmaf(xv.y, wv.y, s.y);
                s.z = fmaf(xv.z, wv.z, s.z); s.w = fmaf(xv.w, wv.w, s.w);
            }
        } else {
            for (int t = 0; t < taps; t++) {
                float4 xv = Xs[r + t][c4];
                float4 wv = Dws[t][c4];
                s.x = fmaf(xv.x, wv.x, s.x); s.y = fmaf(xv.y, wv.y, s.y);
                s.z = fmaf(xv.z, wv.z, s.z); s.w = fmaf(xv.w, wv.w, s.w);
            }
        }
        *reinterpret_cast<float4*>(y + (size_t)q * K + k0 + c4 * 4) = s;
    }
}

// Software-pipelined double-buffered 1x1 pointwise GEMM (BK=8 -> 12,544 B SMEM = 3 blocks/SM, 0 spills on sm_70..89).
#define BK_PW 8
extern "C" __global__ void __launch_bounds__(256, 3) gemm_1x1(
        const float* __restrict__ x, const float* __restrict__ pw, float* __restrict__ y,
        const float* __restrict__ b, const unsigned char* __restrict__ valid, int rows, int N, int K, int act) {
    __shared__ float As[2][BK_PW][BM + 4];
    __shared__ float Bs[2][BK_PW][BN];

    int tid = threadIdx.x;
    int tx = tid & 15;
    int ty = tid >> 4;
    int m0 = blockIdx.y * BM;
    int n0 = blockIdx.x * BN;

    int ar = tid >> 1;
    int ac = (tid & 1) * 4;
    int q = m0 + ar;
    int br = tid >> 4;
    int bc4 = tid & 15;

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;

    // Prologue: load k0 = 0
    {
        float4 va = (q < rows) ? *reinterpret_cast<const float4*>(x + (size_t)q * K + ac) : make_float4(0.f, 0.f, 0.f, 0.f);
        As[0][ac][ar] = va.x; As[0][ac + 1][ar] = va.y; As[0][ac + 2][ar] = va.z; As[0][ac + 3][ar] = va.w;
        if (br < BK_PW) {
            *reinterpret_cast<float4*>(&Bs[0][br][bc4 * 4]) =
                *reinterpret_cast<const float4*>(pw + (size_t)br * N + n0 + bc4 * 4);
        }
    }
    __syncthreads();

    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK_PW) {
        int nxt = cur ^ 1;
        float4 na = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 nb = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k0 + BK_PW < K) {
            if (q < rows) na = *reinterpret_cast<const float4*>(x + (size_t)q * K + k0 + BK_PW + ac);
            if (br < BK_PW) nb = *reinterpret_cast<const float4*>(pw + (size_t)(k0 + BK_PW + br) * N + n0 + bc4 * 4);
        }

        #pragma unroll
        for (int k = 0; k < BK_PW; k++) {
            float4 w = *reinterpret_cast<const float4*>(&Bs[cur][k][tx * 4]);
            float4 a0 = *reinterpret_cast<const float4*>(&As[cur][k][ty * 8]);
            acc[0][0] = fmaf(a0.x, w.x, acc[0][0]); acc[0][1] = fmaf(a0.x, w.y, acc[0][1]);
            acc[0][2] = fmaf(a0.x, w.z, acc[0][2]); acc[0][3] = fmaf(a0.x, w.w, acc[0][3]);
            acc[1][0] = fmaf(a0.y, w.x, acc[1][0]); acc[1][1] = fmaf(a0.y, w.y, acc[1][1]);
            acc[1][2] = fmaf(a0.y, w.z, acc[1][2]); acc[1][3] = fmaf(a0.y, w.w, acc[1][3]);
            acc[2][0] = fmaf(a0.z, w.x, acc[2][0]); acc[2][1] = fmaf(a0.z, w.y, acc[2][1]);
            acc[2][2] = fmaf(a0.z, w.z, acc[2][2]); acc[2][3] = fmaf(a0.z, w.w, acc[2][3]);
            acc[3][0] = fmaf(a0.w, w.x, acc[3][0]); acc[3][1] = fmaf(a0.w, w.y, acc[3][1]);
            acc[3][2] = fmaf(a0.w, w.z, acc[3][2]); acc[3][3] = fmaf(a0.w, w.w, acc[3][3]);
            float4 a1 = *reinterpret_cast<const float4*>(&As[cur][k][ty * 8 + 4]);
            acc[4][0] = fmaf(a1.x, w.x, acc[4][0]); acc[4][1] = fmaf(a1.x, w.y, acc[4][1]);
            acc[4][2] = fmaf(a1.x, w.z, acc[4][2]); acc[4][3] = fmaf(a1.x, w.w, acc[4][3]);
            acc[5][0] = fmaf(a1.y, w.x, acc[5][0]); acc[5][1] = fmaf(a1.y, w.y, acc[5][1]);
            acc[5][2] = fmaf(a1.y, w.z, acc[5][2]); acc[5][3] = fmaf(a1.y, w.w, acc[5][3]);
            acc[6][0] = fmaf(a1.z, w.x, acc[6][0]); acc[6][1] = fmaf(a1.z, w.y, acc[6][1]);
            acc[6][2] = fmaf(a1.z, w.z, acc[6][2]); acc[6][3] = fmaf(a1.z, w.w, acc[6][3]);
            acc[7][0] = fmaf(a1.w, w.x, acc[7][0]); acc[7][1] = fmaf(a1.w, w.y, acc[7][1]);
            acc[7][2] = fmaf(a1.w, w.z, acc[7][2]); acc[7][3] = fmaf(a1.w, w.w, acc[7][3]);
        }

        if (k0 + BK_PW < K) {
            As[nxt][ac][ar] = na.x; As[nxt][ac + 1][ar] = na.y; As[nxt][ac + 2][ar] = na.z; As[nxt][ac + 3][ar] = na.w;
            if (br < BK_PW) *reinterpret_cast<float4*>(&Bs[nxt][br][bc4 * 4]) = nb;
            __syncthreads();
        }
        cur = nxt;
    }

    int ch0 = n0 + tx * 4;
    float4 bv = *reinterpret_cast<const float4*>(b + ch0);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r = m0 + ty * 8 + i;
        if (r >= rows) continue;
        float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (valid[r]) {
            float v0 = acc[i][0] + bv.x;
            float v1 = acc[i][1] + bv.y;
            float v2 = acc[i][2] + bv.z;
            float v3 = acc[i][3] + bv.w;
            if (act) {
                v0 = tanh_fast(v0); v1 = tanh_fast(v1); v2 = tanh_fast(v2); v3 = tanh_fast(v3);
            }
            out4 = make_float4(v0, v1, v2, v3);
        }
        *reinterpret_cast<float4*>(y + (size_t)r * N + ch0) = out4;
    }
}

// Pointwise GEMM for v5 StudentV5: BK=8 double-buffered (3 blocks/SM), SiLU (act == 2) + optional residual add.
extern "C" __global__ void __launch_bounds__(256, 3) gemm_1x1_v5(
        const float* __restrict__ x, const float* __restrict__ pw, float* y,
        const float* __restrict__ b, const unsigned char* __restrict__ valid, const float* res,
        int rows, int N, int K, int act) {
    __shared__ float As[2][BK_PW][BM + 4];
    __shared__ float Bs[2][BK_PW][BN];

    int tid = threadIdx.x;
    int tx = tid & 15;
    int ty = tid >> 4;
    int m0 = blockIdx.y * BM;
    int n0 = blockIdx.x * BN;

    int ar = tid >> 1;
    int ac = (tid & 1) * 4;
    int q = m0 + ar;
    int br = tid >> 4;
    int bc4 = tid & 15;

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;

    {
        float4 va = (q < rows) ? *reinterpret_cast<const float4*>(x + (size_t)q * K + ac) : make_float4(0.f, 0.f, 0.f, 0.f);
        As[0][ac][ar] = va.x; As[0][ac + 1][ar] = va.y; As[0][ac + 2][ar] = va.z; As[0][ac + 3][ar] = va.w;
        if (br < BK_PW) {
            *reinterpret_cast<float4*>(&Bs[0][br][bc4 * 4]) =
                *reinterpret_cast<const float4*>(pw + (size_t)br * N + n0 + bc4 * 4);
        }
    }
    __syncthreads();

    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK_PW) {
        int nxt = cur ^ 1;
        float4 na = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 nb = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k0 + BK_PW < K) {
            if (q < rows) na = *reinterpret_cast<const float4*>(x + (size_t)q * K + k0 + BK_PW + ac);
            if (br < BK_PW) nb = *reinterpret_cast<const float4*>(pw + (size_t)(k0 + BK_PW + br) * N + n0 + bc4 * 4);
        }

        #pragma unroll
        for (int k = 0; k < BK_PW; k++) {
            float4 w = *reinterpret_cast<const float4*>(&Bs[cur][k][tx * 4]);
            float4 a0 = *reinterpret_cast<const float4*>(&As[cur][k][ty * 8]);
            acc[0][0] = fmaf(a0.x, w.x, acc[0][0]); acc[0][1] = fmaf(a0.x, w.y, acc[0][1]);
            acc[0][2] = fmaf(a0.x, w.z, acc[0][2]); acc[0][3] = fmaf(a0.x, w.w, acc[0][3]);
            acc[1][0] = fmaf(a0.y, w.x, acc[1][0]); acc[1][1] = fmaf(a0.y, w.y, acc[1][1]);
            acc[1][2] = fmaf(a0.y, w.z, acc[1][2]); acc[1][3] = fmaf(a0.y, w.w, acc[1][3]);
            acc[2][0] = fmaf(a0.z, w.x, acc[2][0]); acc[2][1] = fmaf(a0.z, w.y, acc[2][1]);
            acc[2][2] = fmaf(a0.z, w.z, acc[2][2]); acc[2][3] = fmaf(a0.z, w.w, acc[2][3]);
            acc[3][0] = fmaf(a0.w, w.x, acc[3][0]); acc[3][1] = fmaf(a0.w, w.y, acc[3][1]);
            acc[3][2] = fmaf(a0.w, w.z, acc[3][2]); acc[3][3] = fmaf(a0.w, w.w, acc[3][3]);
            float4 a1 = *reinterpret_cast<const float4*>(&As[cur][k][ty * 8 + 4]);
            acc[4][0] = fmaf(a1.x, w.x, acc[4][0]); acc[4][1] = fmaf(a1.x, w.y, acc[4][1]);
            acc[4][2] = fmaf(a1.x, w.z, acc[4][2]); acc[4][3] = fmaf(a1.x, w.w, acc[4][3]);
            acc[5][0] = fmaf(a1.y, w.x, acc[5][0]); acc[5][1] = fmaf(a1.y, w.y, acc[5][1]);
            acc[5][2] = fmaf(a1.y, w.z, acc[5][2]); acc[5][3] = fmaf(a1.y, w.w, acc[5][3]);
            acc[6][0] = fmaf(a1.z, w.x, acc[6][0]); acc[6][1] = fmaf(a1.z, w.y, acc[6][1]);
            acc[6][2] = fmaf(a1.z, w.z, acc[6][2]); acc[6][3] = fmaf(a1.z, w.w, acc[6][3]);
            acc[7][0] = fmaf(a1.w, w.x, acc[7][0]); acc[7][1] = fmaf(a1.w, w.y, acc[7][1]);
            acc[7][2] = fmaf(a1.w, w.z, acc[7][2]); acc[7][3] = fmaf(a1.w, w.w, acc[7][3]);
        }

        if (k0 + BK_PW < K) {
            As[nxt][ac][ar] = na.x; As[nxt][ac + 1][ar] = na.y; As[nxt][ac + 2][ar] = na.z; As[nxt][ac + 3][ar] = na.w;
            if (br < BK_PW) *reinterpret_cast<float4*>(&Bs[nxt][br][bc4 * 4]) = nb;
            __syncthreads();
        }
        cur = nxt;
    }

    int ch0 = n0 + tx * 4;
    float4 bv = *reinterpret_cast<const float4*>(b + ch0);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r = m0 + ty * 8 + i;
        if (r >= rows) continue;
        size_t o = (size_t)r * N + ch0;
        float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (valid[r]) {
            float v0 = acc[i][0] + bv.x;
            float v1 = acc[i][1] + bv.y;
            float v2 = acc[i][2] + bv.z;
            float v3 = acc[i][3] + bv.w;
            if (act == 2) {
                v0 = v0 / (1.f + expf(-v0));
                v1 = v1 / (1.f + expf(-v1));
                v2 = v2 / (1.f + expf(-v2));
                v3 = v3 / (1.f + expf(-v3));
            }
            if (res) {
                float4 rv = *reinterpret_cast<const float4*>(res + o);
                v0 += rv.x; v1 += rv.y; v2 += rv.z; v3 += rv.w;
            }
            out4 = make_float4(v0, v1, v2, v3);
        }
        *reinterpret_cast<float4*>(y + o) = out4;
    }
}

// v5 StudentV5 stem: gather emb_core(16) + emb_res(8) + stats(6) -> linear(30 -> D).
// One block per row, blockDim.x == D (64 or 128).
extern "C" __global__ void v5_stem(
        const int* __restrict__ core, const int* __restrict__ res, const float* __restrict__ stats,
        const unsigned char* __restrict__ valid, const float* __restrict__ ec, const float* __restrict__ er,
        const float* __restrict__ stem_w, const float* __restrict__ stem_b, float* __restrict__ x,
        int rows, int D) {
    __shared__ float inp[32];
    int r = blockIdx.x;
    int ch = threadIdx.x;
    if (r >= rows || ch >= D) return;
    if (!valid[r]) {
        x[(size_t)r * D + ch] = 0.f;
        return;
    }
    if (ch < 16) {
        inp[ch] = ec[(size_t)core[r] * 16 + ch];
    } else if (ch < 24) {
        inp[ch] = er[(size_t)res[r] * 8 + (ch - 16)];
    } else if (ch < 30) {
        inp[ch] = stats[(size_t)r * 6 + (ch - 24)];
    }
    __syncthreads();
    float sum = stem_b[ch];
    #pragma unroll 6
    for (int k = 0; k < 30; k++) {
        sum = fmaf(inp[k], stem_w[(size_t)k * D + ch], sum);
    }
    x[(size_t)r * D + ch] = sum;
}

// v5 StudentV5 dilated depthwise conv (k=7) + per-row LayerNorm (eps=1e-5).
// One block per row, blockDim.x == D (64 or 128).
extern "C" __global__ void v5_dw_ln(
        const float* __restrict__ x, const float* __restrict__ dw, const float* __restrict__ dw_b,
        const float* __restrict__ ln_w, const float* __restrict__ ln_b, const unsigned char* __restrict__ valid,
        float* __restrict__ y, int rows, int D, int k_size, int dil) {
    __shared__ float smem[256];
    int r = blockIdx.x;
    int ch = threadIdx.x;
    if (r >= rows || ch >= D) return;
    if (!valid[r]) {
        y[(size_t)r * D + ch] = 0.f;
        return;
    }
    int half = (k_size - 1) >> 1;
    float v = dw_b[ch];
    for (int j = 0; j < k_size; j++) {
        int q = r + (j - half) * dil;
        if (q >= 0 && q < rows) {
            v = fmaf(x[(size_t)q * D + ch], dw[(size_t)ch * k_size + j], v);
        }
    }
    smem[ch] = v;
    __syncthreads();
    // Parallel reduction for mean
    for (int stride = D >> 1; stride > 0; stride >>= 1) {
        if (ch < stride) smem[ch] += smem[ch + stride];
        __syncthreads();
    }
    float mean = smem[0] / (float)D;
    __syncthreads();
    float diff = v - mean;
    smem[ch] = diff * diff;
    __syncthreads();
    for (int stride = D >> 1; stride > 0; stride >>= 1) {
        if (ch < stride) smem[ch] += smem[ch + stride];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)D + 1e-5f);
    y[(size_t)r * D + ch] = fmaf(diff * inv, ln_w[ch], ln_b[ch]);
}

// v5 StudentV5 classification head (D -> 3) + softmax.
extern "C" __global__ void v5_head_softmax(
        const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
        float* __restrict__ out, int rows, int D) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float l0 = b[0], l1 = b[1], l2 = b[2];
    const float* xr = x + (size_t)r * D;
    #pragma unroll 4
    for (int c = 0; c < D; c++) {
        float v = xr[c];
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

// Fused depthwise + pointwise 1D separable conv for N == 64 (folded BN bias).
extern "C" __global__ void __launch_bounds__(256, 3) conv_sep(
        const float* __restrict__ x, const float* __restrict__ dw, const float* __restrict__ pw, float* __restrict__ y,
        const float* __restrict__ b, const unsigned char* __restrict__ valid, int rows, int N, int K, int taps, int act) {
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
            float4 w = *reinterpret_cast<const float4*>(&Bs[k][tx * 4]);
            float4 a0 = *reinterpret_cast<const float4*>(&As[k][ty * 8]);
            acc[0][0] = fmaf(a0.x, w.x, acc[0][0]); acc[0][1] = fmaf(a0.x, w.y, acc[0][1]);
            acc[0][2] = fmaf(a0.x, w.z, acc[0][2]); acc[0][3] = fmaf(a0.x, w.w, acc[0][3]);
            acc[1][0] = fmaf(a0.y, w.x, acc[1][0]); acc[1][1] = fmaf(a0.y, w.y, acc[1][1]);
            acc[1][2] = fmaf(a0.y, w.z, acc[1][2]); acc[1][3] = fmaf(a0.y, w.w, acc[1][3]);
            acc[2][0] = fmaf(a0.z, w.x, acc[2][0]); acc[2][1] = fmaf(a0.z, w.y, acc[2][1]);
            acc[2][2] = fmaf(a0.z, w.z, acc[2][2]); acc[2][3] = fmaf(a0.z, w.w, acc[2][3]);
            acc[3][0] = fmaf(a0.w, w.x, acc[3][0]); acc[3][1] = fmaf(a0.w, w.y, acc[3][1]);
            acc[3][2] = fmaf(a0.w, w.z, acc[3][2]); acc[3][3] = fmaf(a0.w, w.w, acc[3][3]);
            float4 a1 = *reinterpret_cast<const float4*>(&As[k][ty * 8 + 4]);
            acc[4][0] = fmaf(a1.x, w.x, acc[4][0]); acc[4][1] = fmaf(a1.x, w.y, acc[4][1]);
            acc[4][2] = fmaf(a1.x, w.z, acc[4][2]); acc[4][3] = fmaf(a1.x, w.w, acc[4][3]);
            acc[5][0] = fmaf(a1.y, w.x, acc[5][0]); acc[5][1] = fmaf(a1.y, w.y, acc[5][1]);
            acc[5][2] = fmaf(a1.y, w.z, acc[5][2]); acc[5][3] = fmaf(a1.y, w.w, acc[5][3]);
            acc[6][0] = fmaf(a1.z, w.x, acc[6][0]); acc[6][1] = fmaf(a1.z, w.y, acc[6][1]);
            acc[6][2] = fmaf(a1.z, w.z, acc[6][2]); acc[6][3] = fmaf(a1.z, w.w, acc[6][3]);
            acc[7][0] = fmaf(a1.w, w.x, acc[7][0]); acc[7][1] = fmaf(a1.w, w.y, acc[7][1]);
            acc[7][2] = fmaf(a1.w, w.z, acc[7][2]); acc[7][3] = fmaf(a1.w, w.w, acc[7][3]);
        }
        __syncthreads();
    }

    int ch0 = n0 + tx * 4;
    float4 bv = *reinterpret_cast<const float4*>(b + ch0);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r = m0 + ty * 8 + i;
        if (r >= rows) continue;
        float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (valid[r]) {
            float v0 = acc[i][0] + bv.x;
            float v1 = acc[i][1] + bv.y;
            float v2 = acc[i][2] + bv.z;
            float v3 = acc[i][3] + bv.w;
            if (act) {
                v0 = tanh_fast(v0); v1 = tanh_fast(v1); v2 = tanh_fast(v2); v3 = tanh_fast(v3);
            }
            out4 = make_float4(v0, v1, v2, v3);
        }
        *reinterpret_cast<float4*>(y + (size_t)r * N + ch0) = out4;
    }
}

// Multi-tap 1D convolution with double-buffered Bs across taps and folded BN bias.
extern "C" __global__ void __launch_bounds__(256, 3) conv(
        const float* __restrict__ x, const float* __restrict__ W, float* y,
        const float* __restrict__ b, const unsigned char* __restrict__ valid, const float* res,
        int rows, int N, int K, int taps, int act) {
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
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r = m0 + ty * 8 + i;
        if (r >= rows) continue;
        size_t o = (size_t)r * N + ch0;
        float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (valid[r]) {
            float v0 = acc[i][0] + bv.x;
            float v1 = acc[i][1] + bv.y;
            float v2 = acc[i][2] + bv.z;
            float v3 = acc[i][3] + bv.w;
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
