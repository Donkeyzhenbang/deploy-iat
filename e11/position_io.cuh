// E10: same v3 ABI and FP rounding as E08c. Two neighboring columns per thread.
// Each source row supplies both columns; Rows=2 also shares the middle two rows.
template <bool Outer, int Rows, bool Shuffle>
__global__ void pos_io(const __half* x, const __half* offset, const __half* skip, __half* y, int h,
                       int w, Coeff p) {
  const int lane = threadIdx.x, c = blockIdx.z;
  const int col = (blockIdx.x * 32 + lane) * 2;
  const int row = (blockIdx.y * blockDim.y + threadIdx.y) * Rows;
  const int base = c * h * w;
  float a[Rows] = {}, b[Rows] = {};
  __half2 center[Rows];
#pragma unroll
  for (int sy = -1; sy <= Rows; sy++) {
    int ry = row + sy;
    const int i = base + ry * w + col;
    bool valid = ry >= 0 && ry < h && col < w;
    __half2 pair = valid ? *reinterpret_cast<const __half2*>(x + i) : __float2half2_rn(0.f);
    if (sy >= 0 && sy < Rows) center[sy] = pair;
    float2 xy = __half22float2(pair);
    float left = 0.f, right = 0.f;
    if (Shuffle) {
      left = __shfl_up_sync(0xffffffff, xy.y, 1);
      right = __shfl_down_sync(0xffffffff, xy.x, 1);
    }
    if (!Shuffle || lane == 0) left = (valid && col > 0) ? __half2float(x[i - 1]) : 0.f;
    if (!Shuffle || lane == 31) right = (valid && col + 2 < w) ? __half2float(x[i + 2]) : 0.f;
#pragma unroll
    for (int j = 0; j < Rows; j++) {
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
  if (col >= w) return;
  __half t = offset[c];
#pragma unroll
  for (int j = 0; j < Rows; j++)
    if (row + j < h) {
      int i = base + (row + j) * w + col;
      __half u = tail<Outer>(a[j], __low2half(center[j]), i, c, p, t, skip);
      __half v = tail<Outer>(b[j], __high2half(center[j]), i + 1, c, p, t, skip);
      *reinterpret_cast<__half2*>(y + i) = __halves2half2(u, v);
    }
}
