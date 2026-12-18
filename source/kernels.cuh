// Fixed-shape FRGE + display-space LHP. FP32 linear RGB [0,1] I/O.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
struct Logger : nvinfer1::ILogger {
  void log(Severity s, const char* m) noexcept override {
    if (s <= Severity::kWARNING) std::cerr << m << '\n';
  }
};
void ck(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
__device__ float smooth(float x, float lo, float hi) {
  float t = fminf(1.f, fmaxf(0.f, (x - lo) / (hi - lo)));
  return t * t * (3.f - 2.f * t);
}
__global__ void mask_kernel(const float* x, const float* y, float* m, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float a = fmaxf(x[i], fmaxf(x[n + i], x[2 * n + i]));
  float b = fmaxf(y[i], fmaxf(y[n + i], y[2 * n + i]));
  m[i] = smooth(a, .45f, .90f) * smooth(b, .80f, .98f);
}
__global__ void horizontal(const float* a, float* b, int h, int w, int r) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= h * w) return;
  int x = i % w;
  int lo = max(0, x - r), hi = min(w - 1, x + r);
  float s = 0;
  for (int j = lo; j <= hi; j++) s += a[i - x + j];
  b[i] = s / float(hi - lo + 1);
}
__global__ void vertical_blend(const float* x, const float* y, const float* a,
                               float* out, int h, int w, int r) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, n = h * w;
  if (i >= n) return;
  int row = i / w, col = i % w;
  int lo = max(0, row - r), hi = min(h - 1, row + r);
  float s = 0;
  for (int j = lo; j <= hi; j++) s += a[j * w + col];
  float m = s / float(hi - lo + 1);
  for (int c = 0; c < 3; c++) {
    int j = i + c * n;
    out[j] = y[j] + m * (x[j] - y[j]);
  }
}
struct Dev {
  float* p = nullptr;
  void alloc(size_t n) { ck(cudaMalloc(&p, n * sizeof(float))); }
  ~Dev() {
    if (p) cudaFree(p);
  }
};
