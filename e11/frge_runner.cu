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
__global__ void vertical_blend(const float* x, const float* y, const float* a, float* out, int h,
                               int w, int r) {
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
int main(int argc, char** argv) try {
  if (argc != 5 && argc != 9)
    throw std::runtime_error("engine H W lhp(0|1) [bench iterations warmup output.csv]");
  int h = std::stoi(argv[2]), w = std::stoi(argv[3]), hp = std::stoi(argv[4]), n = h * w;
  if (h < 1 || w < 1 || (hp != 0 && hp != 1)) throw std::runtime_error("invalid arguments");
  Logger log;
  initLibNvInferPlugins(&log, "");
  std::ifstream f(argv[1], std::ios::binary);
  if (!f) throw std::runtime_error("engine missing");
  std::vector<char> blob((std::istreambuf_iterator<char>(f)), {});
  std::unique_ptr<nvinfer1::IRuntime> rt(nvinfer1::createInferRuntime(log));
  std::unique_ptr<nvinfer1::ICudaEngine> en(rt->deserializeCudaEngine(blob.data(), blob.size()));
  if (!en || en->getNbBindings() != 2) throw std::runtime_error("requires two bindings");
  std::unique_ptr<nvinfer1::IExecutionContext> ctx(en->createExecutionContext());
  int in = en->getBindingIndex("input"), out = 1 - in;
  if (in < 0 || !en->bindingIsInput(in) || en->bindingIsInput(out))
    throw std::runtime_error("I/O mismatch");
  if (!ctx->setBindingDimensions(in, nvinfer1::Dims4{1, 3, h, w}))
    throw std::runtime_error("shape rejected");
  Dev buffers[2], mask, tmp, protected_out;
  void* bindings[2];
  for (int i = 0; i < 2; i++) {
    if (en->getBindingDataType(i) != nvinfer1::DataType::kFLOAT ||
        en->getBindingFormat(i) != nvinfer1::TensorFormat::kLINEAR)
      throw std::runtime_error("requires FP32 LINEAR");
    auto d = ctx->getBindingDimensions(i);
    if (d.nbDims != 4 || d.d[0] != 1 || d.d[1] != 3 || d.d[2] != h || d.d[3] != w)
      throw std::runtime_error("unexpected dimensions");
    buffers[i].alloc(3 * n);
    bindings[i] = buffers[i].p;
  }
  mask.alloc(n);
  tmp.alloc(n);
  protected_out.alloc(3 * n);
  float *x = nullptr, *y = nullptr;
  ck(cudaMallocHost(&x, 3 * n * sizeof(float)));
  ck(cudaMallocHost(&y, 3 * n * sizeof(float)));
  cudaStream_t stream;
  ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  // Python round uses ties-to-even. nearbyint uses the same default rounding mode.
  int kernel = std::max(1, int(std::nearbyint(std::min(h, w) * .02)));
  kernel += 1 - kernel % 2;
  int r = kernel / 2;
  auto enqueue = [&]() {
    if (!ctx->enqueueV2(bindings, stream, nullptr)) throw std::runtime_error("enqueue failed");
    if (hp) {
      int blocks = (n + 255) / 256;
      mask_kernel<<<blocks, 256, 0, stream>>>(buffers[in].p, buffers[out].p, mask.p, n);
      horizontal<<<blocks, 256, 0, stream>>>(mask.p, tmp.p, h, w, r);
      vertical_blend<<<blocks, 256, 0, stream>>>(buffers[in].p, buffers[out].p, tmp.p,
                                                 protected_out.p, h, w, r);
      ck(cudaGetLastError());
    }
  };
  std::fill(x, x + 3 * n, .1f);
  ck(cudaMemcpyAsync(buffers[in].p, x, 3 * n * 4, cudaMemcpyHostToDevice, stream));
  enqueue();
  ck(cudaStreamSynchronize(stream));
  cudaGraph_t graph;
  cudaGraphExec_t executable;
  ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  enqueue();
  ck(cudaStreamEndCapture(stream, &graph));
  ck(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  if (argc == 5) {
    while (std::cin.read(reinterpret_cast<char*>(x), 3 * n * 4)) {
      ck(cudaMemcpyAsync(buffers[in].p, x, 3 * n * 4, cudaMemcpyHostToDevice, stream));
      ck(cudaGraphLaunch(executable, stream));
      ck(cudaMemcpyAsync(y, hp ? protected_out.p : buffers[out].p, 3 * n * 4,
                         cudaMemcpyDeviceToHost, stream));
      ck(cudaStreamSynchronize(stream));
      std::cout.write(reinterpret_cast<char*>(y), 3 * n * 4);
      std::cout.flush();
      if (!std::cout) throw std::runtime_error("output pipe failed");
    }
    if (std::cin.gcount() != 0) throw std::runtime_error("truncated input");
  } else {
    if (std::string(argv[5]) != "bench") throw std::runtime_error("unknown mode");
    int it = std::stoi(argv[6]), warm = std::stoi(argv[7]);
    if (it < 1 || warm < 1 || std::ifstream(argv[8]).good())
      throw std::runtime_error("invalid count or output exists");
    for (int i = 0; i < warm; i++) {
      ck(cudaGraphLaunch(executable, stream));
      ck(cudaStreamSynchronize(stream));
    }
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a));
    ck(cudaEventCreate(&b));
    std::ofstream csv(argv[8]);
    csv << "iteration,gpu_ms,host_sync_ms\n" << std::setprecision(10);
    for (int i = 0; i < it; i++) {
      auto t = std::chrono::steady_clock::now();
      ck(cudaEventRecord(a, stream));
      ck(cudaGraphLaunch(executable, stream));
      ck(cudaEventRecord(b, stream));
      ck(cudaEventSynchronize(b));
      float ms;
      ck(cudaEventElapsedTime(&ms, a, b));
      double wall =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
      csv << i << ',' << ms << ',' << wall << '\n';
    }
    ck(cudaEventDestroy(a));
    ck(cudaEventDestroy(b));
  }
  ck(cudaGraphExecDestroy(executable));
  ck(cudaGraphDestroy(graph));
  ck(cudaStreamDestroy(stream));
  ck(cudaFreeHost(x));
  ck(cudaFreeHost(y));
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
