#pragma once
// E11 fixed N=1,C=16. One block covers all channels of 32 columns.
// A shared-memory transpose makes each half warp store one whole NHWC pixel.
using H = __half;
using V = __half2;
struct Weights {
  float p[177];
};
template <int R, bool Pack>
__device__ __forceinline__ void storeTile(V (&tile)[R][16][17], V (&out)[R], H* dst, int h, int w) {
  const int c = threadIdx.y, x = threadIdx.x;
  if (Pack) {
#pragma unroll
    for (int j = 0; j < R; j++) tile[j][c][x] = out[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < R; j++) {
      int i = blockIdx.y * R + j, k = blockIdx.x * 32 + 2 * c;
      V v = tile[j][x][c];
      if (i < h && k < w) {
        dst[(i * w + k) * 16 + x] = __low2half(v);
        dst[(i * w + k + 1) * 16 + x] = __high2half(v);
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < R; j++) {
      int i = blockIdx.y * R + j, k = blockIdx.x * 32 + 2 * x;
      if (i < h && k < w) reinterpret_cast<V*>(dst)[(c * h + i) * (w / 2) + k / 2] = out[j];
    }
  }
}
template <int R, bool Pack>
__global__ void verticalRows(const V* x, const V* u, H* dst, int h, int w, Params p) {
  const int c = threadIdx.y, q = blockIdx.x * 16 + threadIdx.x, row = blockIdx.y * R;
  const int pitch = w / 2, base = c * h * pitch + q;
  V lines[R + 6], out[R];
  __shared__ V tile[R][16][17];
#pragma unroll
  for (int i = 0; i < R + 6; i++) {
    int r = reflect(row + i - 3, h);
    lines[i] = (q < pitch && r >= 0 && r < h) ? u[base + r * pitch] : __float2half2_rn(0);
  }
#pragma unroll
  for (int j = 0; j < R; j++) {
    float a = 0, b = 0;
#pragma unroll
    for (int k = 0; k < 7; k++) {
      float2 f = __half22float2(lines[j + k]);
      a += f.x;
      b += f.y;
    }
    V low = __floats2half2_rn(a / 7.f, b / 7.f), high = __hsub2(lines[j + 3], low);
    V v = __hadd2(__hmul2(__float2half2_rn(p.v[32 + c]), low),
                  __hmul2(__float2half2_rn(p.v[48 + c]), high));
    V z = (q < pitch && row + j < h) ? x[base + (row + j) * pitch] : __float2half2_rn(0);
    float2 beta = __half22float2(__hmul2(z, __float2half2_rn(p.v[64 + c])));
    float2 gamma = __half22float2(__hmul2(v, __float2half2_rn(p.v[80 + c])));
    float2 orig = __half22float2(z);
    out[j] = __floats2half2_rn(orig.x + (beta.x + gamma.x) * p.v[96],
                               orig.y + (beta.y + gamma.y) * p.v[96]);
  }
  storeTile<R, Pack>(tile, out, dst, h, w);
}
__global__ void mulPacked(const H* x, const H* offset, const H* skip, H* y, int h, int w,
                          frge_pos_v3::Coeff p) {
  const int c = threadIdx.y, col = (blockIdx.x * 16 + threadIdx.x) * 2, row = blockIdx.y * 2;
  const int base = c * h * w;
  float a[2] = {}, b[2] = {};
  V center[2], out[2];
  __shared__ V tile[2][16][17];
#pragma unroll
  for (int sy = -1; sy <= 2; sy++) {
    int r = row + sy, i = base + r * w + col;
    bool valid = r >= 0 && r < h && col < w;
    V pair = valid ? *reinterpret_cast<const V*>(x + i) : __float2half2_rn(0.f);
    if (sy >= 0 && sy < 2) center[sy] = pair;
    float2 xy = __half22float2(pair);
    float left = (valid && col > 0) ? __half2float(x[i - 1]) : 0.f;
    float right = (valid && col + 2 < w) ? __half2float(x[i + 2]) : 0.f;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int ky = sy - j + 1;
      if (ky >= 0 && ky < 3) {
        float k0 = __half2float(p.w[c * 9 + ky * 3]), k1 = __half2float(p.w[c * 9 + ky * 3 + 1]),
              k2 = __half2float(p.w[c * 9 + ky * 3 + 2]);
        a[j] = __fmaf_rn(left, k0, a[j]);
        b[j] = __fmaf_rn(xy.x, k0, b[j]);
        a[j] = __fmaf_rn(xy.x, k1, a[j]);
        b[j] = __fmaf_rn(xy.y, k1, b[j]);
        a[j] = __fmaf_rn(xy.y, k2, a[j]);
        b[j] = __fmaf_rn(right, k2, b[j]);
      }
    }
  }
  H t = offset[c];
#pragma unroll
  for (int j = 0; j < 2; j++) {
    out[j] = __float2half2_rn(0);
    if (row + j < h && col < w) {
      int i = base + (row + j) * w + col;
      H u = frge_pos_v3::tail<true>(a[j], __low2half(center[j]), i, c, p, t, skip);
      H v = frge_pos_v3::tail<true>(b[j], __high2half(center[j]), i + 1, c, p, t, skip);
      out[j] = __halves2half2(u, v);
    }
  }
  storeTile<2, true>(tile, out, y, h, w);
}
// HWC8 with C=16 has no padding. Each thread computes two channels, four rows.
template <int R>
__global__ void contrast(const V* x, V* y, int h, int w) {
  int q = blockIdx.x * blockDim.x + threadIdx.x, pitch = w * 8, row = blockIdx.y * R;
  if (q >= pitch) return;
  float2 a[R] = {};
  V center[R];
#pragma unroll
  for (int sy = -1; sy <= R; sy++) {
#pragma unroll
    for (int dx = -1; dx <= 1; dx++) {
      int k = q + 8 * dx, r = row + sy;
      V v = (k >= 0 && k < pitch && r >= 0 && r < h) ? x[r * pitch + k] : __float2half2_rn(0);
      if (dx == 0 && sy >= 0 && sy < R) center[sy] = v;
      float2 t = __half22float2(v);
#pragma unroll
      for (int i = 0; i < R; i++)
        if (sy >= i - 1 && sy <= i + 1) {
          a[i].x += t.x;
          a[i].y += t.y;
        }
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++)
    if (row + i < h) {
      V avg = __floats2half2_rn(a[i].x * (1.f / 9), a[i].y * (1.f / 9));
      y[(row + i) * pitch + q] = __habs2(__hsub2(center[i], avg));
    }
}
// Padded single-channel estimator output uses 8 half values per spatial position.
__global__ void gate(const float4* x, const H* logits, float4* y, int pixels) {
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= 2 * pixels) return;
  float4 a = x[q];
  float t = __half2float(logits[(q / 2) * 8]) * .5f;
  float s = tanhf(t) * .5f + .5f;
  float factor = __fmaf_rn(.7f, s, .3f);
  V* v = reinterpret_cast<V*>(&a);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float2 z = __half22float2(v[j]);
    v[j] = __floats2half2_rn(z.x * factor, z.y * factor);
  }
  y[q] = a;
}
