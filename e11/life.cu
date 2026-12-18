// Fixed plugin contracts, including partial tiles and malformed serialization.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
#include <iostream>
#include <cstring>
#include <cmath>
using namespace nvinfer1;
void check(bool ok) {
  if (!ok) throw std::runtime_error("plugin contract");
}
void cu(cudaError_t s) {
  if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
int main() try {
  auto cr = getPluginRegistry()->getPluginCreator("FrgeLocal11", "1", "");
  check(cr != nullptr);
  int tests = 0;
  for (int k = 1; k <= 6; k++) {
    float weight[178] = {};
    weight[0] = k;
    if (k == 2) weight[177] = 1;
    PluginField f{"values", weight, PluginFieldType::kFLOAT32, 178};
    PluginFieldCollection fs{1, &f};
    auto o = cr->createPlugin("test", &fs);
    check(o != nullptr);
    auto a = static_cast<IPluginV2DynamicExt*>(o->clone());
    check(a != nullptr);
    std::vector<unsigned char> v(o->getSerializationSize());
    o->serialize(v.data());
    o->destroy();
    auto b = static_cast<IPluginV2DynamicExt*>(cr->deserializePlugin("test", v.data(), v.size()));
    check(b != nullptr);
    check(!cr->deserializePlugin("bad", v.data(), v.size() - 1));
    v[0] ^= 1;
    check(!cr->deserializePlugin("bad", v.data(), v.size()));
    for (auto op : {a, b}) {
      check(op->initialize() == 0);
      op->attachToContext(nullptr, nullptr, nullptr);
      for (int w : {4, 30, 32, 34, 600, 1224}) {
        int h = 7, n = h * w * 16, ni = k == 2 ? 3 : k == 4 ? 2 : 1;
        PluginTensorDesc d[4]{};
        for (int i = 0; i <= ni; i++) {
          d[i].type = DataType::kHALF;
          d[i].dims = Dims4{1, 16, h, w};
          d[i].format = (k == 3 || k == 4 || (i == ni && k != 5)) ? TensorFormat::kHWC8
                                                                  : TensorFormat::kLINEAR;
          if (i == 1 && k == 2) d[i].dims = Dims4{1, 16, 1, 1};
          if (i == 1 && k == 4) d[i].dims = Dims4{1, 1, h, w};
          check(op->supportsFormatCombination(i, d, ni, 1));
        }
        d[ni].type = DataType::kFLOAT;
        check(!op->supportsFormatCombination(ni, d, ni, 1));
        d[ni].type = DataType::kHALF;
        cudaStream_t s;
        cu(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        void *x, *y, *zero, *tmp;
        cu(cudaMalloc(&x, n * 2));
        cu(cudaMalloc(&y, n * 2));
        cu(cudaMalloc(&zero, n * 2));
        cu(cudaMalloc(&tmp, n * 2));
        cu(cudaMemsetAsync(zero, 0, n * 2, s));
        const void* input[] = {x, zero, zero};
        void* output[] = {y};
        std::vector<__half> z(n), out(n);
        cu(cudaStreamSynchronize(s));
        cu(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        check(op->enqueue(d, d + ni, input, output, tmp, s) == 0);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cu(cudaStreamEndCapture(s, &graph));
        cu(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int round : {0, 1}) {
          for (int i = 0; i < n; i++) z[i] = __float2half(float((i + round * 3) % 17 - 8) / 16.f);
          cu(cudaMemcpyAsync(x, z.data(), n * 2, cudaMemcpyHostToDevice, s));
          cu(cudaGraphLaunch(exec, s));
          cu(cudaStreamSynchronize(s));
          cu(cudaMemcpy(out.data(), y, n * 2, cudaMemcpyDeviceToHost));
          for (int i = 0; i < n; i++) {
            int pixel = i / 16, c = i % 16;
            float want = __half2float(z[k == 5 || k == 3 || k == 4 ? i : c * h * w + pixel]);
            if (k == 4) want = __half2float(__float2half_rn(.65f * want));
            if (k == 3) {
              float sum = 0;
              for (int u = -1; u <= 1; u++)
                for (int v = -1; v <= 1; v++) {
                  int r = pixel / w + u, col = pixel % w + v;
                  if (r >= 0 && r < h && col >= 0 && col < w)
                    sum += __half2float(z[(r * w + col) * 16 + c]);
                }
              want = __half2float(
                  __float2half_rn(fabsf(want - __half2float(__float2half_rn(sum / 9.f)))));
            }
            check(fabsf(want - __half2float(out[i])) <= (k == 4 ? .00025f : 0.f));
          }
          tests++;
        }
        d[0].dims.d[3]--;
        check(op->enqueue(d, d + ni, input, output, tmp, s) != 0);
        cu(cudaGraphExecDestroy(exec));
        cu(cudaGraphDestroy(graph));
        cu(cudaStreamDestroy(s));
        for (auto p : {x, y, zero, tmp}) cu(cudaFree(p));
      }
      op->detachFromContext();
      op->terminate();
      check(op->initialize() == 0);
      op->terminate();
      op->destroy();
    }
    std::cout << "PASS kind " << k << " cumulative " << tests << std::endl;
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
