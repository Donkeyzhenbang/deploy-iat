// Fixed plugin contracts, including partial tiles and malformed serialization.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace nvinfer1;
void check(bool ok) {
  if (!ok) throw std::runtime_error("plugin contract");
}
void cu(cudaError_t s) {
  if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
int main() try {
  auto cr = getPluginRegistry()->getPluginCreator("FrgeTwinDW", "1", "");
  check(cr != nullptr);
  int tests = 0;
  {
    float weight[354] = {};
    for (int c = 0; c < 16; c++) {
      weight[c * 9] = .25f;
      weight[177 + c * 9 + 8] = -.5f;
      weight[144 + c] = .125f;
      weight[177 + 160 + c] = -.125f;
    }
    PluginField f{"weights", weight, PluginFieldType::kFLOAT32, 354};
    PluginFieldCollection fs{1, &f};
    weight[176] = 1;
    check(!cr->createPlugin("outer", &fs));
    weight[176] = 0;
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
      for (int w : {2, 30, 62, 64, 66, 600, 1224}) {
        int h = 7, n = h * w * 16, ni = 3;
        PluginTensorDesc d[5]{};
        for (int i = 0; i < 5; i++) {
          d[i].type = DataType::kHALF;
          d[i].dims = (i == 1 || i == 2) ? Dims4{1, 16, 1, 1} : Dims4{1, 16, h, w};
          d[i].format = TensorFormat::kLINEAR;
          check(op->supportsFormatCombination(i, d, 3, 2));
        }
        d[ni].type = DataType::kFLOAT;
        check(!op->supportsFormatCombination(ni, d, ni, 2));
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
        void* output[] = {y, tmp};
        std::vector<__half> z(n), out(n);
        cu(cudaStreamSynchronize(s));
        cu(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        check(op->enqueue(d, d + ni, input, output, nullptr, s) == 0);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cu(cudaStreamEndCapture(s, &graph));
        cu(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int round : {0, 1}) {
          for (int i = 0; i < n; i++) z[i] = __float2half(float((i + round * 3) % 17 - 8) / 16.f);
          cu(cudaMemcpyAsync(x, z.data(), n * 2, cudaMemcpyHostToDevice, s));
          cu(cudaGraphLaunch(exec, s));
          cu(cudaStreamSynchronize(s));
          for (int branch = 0; branch < 2; branch++) {
            cu(cudaMemcpy(out.data(), output[branch], n * 2, cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; i++) {
              int r = (i / w) % h, col = i % w;
              float want = __half2float(z[i]);
              if (branch == 0) {
                want += .125f;
                if (r > 0 && col > 0) want += .25f * __half2float(z[i - w - 1]);
              } else {
                want -= .125f;
                if (r + 1 < h && col + 1 < w) want -= .5f * __half2float(z[i + w + 1]);
              }
              check(want == __half2float(out[i]));
            }
            tests++;
          }
        }
        d[0].dims.d[3]--;
        check(op->enqueue(d, d + ni, input, output, nullptr, s) != 0);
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
    std::cout << "PASS twin outputs " << tests << std::endl;
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
