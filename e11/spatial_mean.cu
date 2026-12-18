// E09b. Fixed batch, channels contiguous. No atomics, no per-call allocation.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <string>
namespace frge_mean {
using namespace nvinfer1;
constexpr uint32_t magic = 0x4d454131u;
constexpr int rows = 128;
constexpr int lanes = 8;
template <bool final>
__global__ void reduce64(const float* in, float* out, int n, float scale) {
  // Each warp reads 32 consecutive channels. The final block sums partials.
  int c = threadIdx.x, y = threadIdx.y;
  int first = final ? 0 : blockIdx.x * rows;
  int end = final ? n : min(n, first + rows);
  float acc = 0.f;
  for (int i = first + y; i < end; i += lanes) acc += in[i * 64 + c];
  __shared__ float v[lanes][64];
  v[y][c] = acc;
  __syncthreads();
  if (y == 0) {
    float a = (v[0][c] + v[1][c]) + (v[2][c] + v[3][c]);
    float b = (v[4][c] + v[5][c]) + (v[6][c] + v[7][c]);
    out[blockIdx.x * 64 + c] = (a + b) * scale;
  }
}
class Mean final : public IPluginV2DynamicExt {
  std::string ns_;

 public:
  const char* getPluginType() const noexcept override { return "FrgeSpatialMean64"; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  int getNbOutputs() const noexcept override { return 1; }
  int initialize() noexcept override { return 0; }
  void terminate() noexcept override {}
  void destroy() noexcept override { delete this; }
  void setPluginNamespace(const char* s) noexcept override {
    try {
      ns_ = s ? s : "";
    } catch (...) {
    }
  }
  const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
  IPluginV2DynamicExt* clone() const noexcept override {
    try {
      return new Mean(*this);
    } catch (...) {
      return nullptr;
    }
  }
  size_t getSerializationSize() const noexcept override { return sizeof(magic); }
  void serialize(void* b) const noexcept override { std::memcpy(b, &magic, sizeof(magic)); }
  DataType getOutputDataType(int, const DataType* t, int) const noexcept override { return t[0]; }
  DimsExprs getOutputDimensions(int, const DimsExprs* d, int, IExprBuilder& b) noexcept override {
    DimsExprs out = d[0];
    out.d[1] = b.constant(1);
    return out;
  }
  bool supportsFormatCombination(int i, const PluginTensorDesc* d, int ni,
                                 int no) noexcept override {
    return ni == 1 && no == 1 && i >= 0 && i < 2 && d[i].format == TensorFormat::kLINEAR &&
           d[i].type == DataType::kFLOAT;
  }
  void configurePlugin(const DynamicPluginTensorDesc*, int, const DynamicPluginTensorDesc*,
                       int) noexcept override {}
  size_t getWorkspaceSize(const PluginTensorDesc*, int, const PluginTensorDesc*,
                          int) const noexcept override {
    return 64 * sizeof(float) * ((78336 + rows - 1) / rows);
  }
  int enqueue(const PluginTensorDesc* in, const PluginTensorDesc*, const void* const* x,
              void* const* y, void* scratch, cudaStream_t stream) noexcept override {
    auto d = in[0].dims;
    if (!scratch || d.nbDims != 3 || d.d[0] != 1 || d.d[2] != 64 || d.d[1] < 1 || d.d[1] > 78336)
      return 1;
    int n = d.d[1], blocks = (n + rows - 1) / rows;
    reduce64<false>
        <<<blocks, dim3(64, lanes), 0, stream>>>((const float*)x[0], (float*)scratch, n, 1.f);
    if (cudaPeekAtLastError() != cudaSuccess) return 1;
    reduce64<true>
        <<<1, dim3(64, lanes), 0, stream>>>((const float*)scratch, (float*)y[0], blocks, 1.f / n);
    return cudaPeekAtLastError() != cudaSuccess;
  }
  void attachToContext(cudnnContext*, cublasContext*, IGpuAllocator*) noexcept override {}
  void detachFromContext() noexcept override {}
};
class MeanCreator final : public IPluginCreator {
  PluginFieldCollection fields_{0, nullptr};
  std::string ns_;

 public:
  const char* getPluginName() const noexcept override { return "FrgeSpatialMean64"; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  const PluginFieldCollection* getFieldNames() noexcept override { return &fields_; }
  void setPluginNamespace(const char* s) noexcept override {
    try {
      ns_ = s ? s : "";
    } catch (...) {
    }
  }
  const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
  IPluginV2* createPlugin(const char*, const PluginFieldCollection*) noexcept override {
    try {
      auto* p = new Mean();
      p->setPluginNamespace(ns_.c_str());
      return p;
    } catch (...) {
      return nullptr;
    }
  }
  IPluginV2* deserializePlugin(const char*, const void* buf, size_t n) noexcept override {
    if (!buf || n != sizeof(magic) || std::memcmp(buf, &magic, n)) return nullptr;
    return createPlugin("", nullptr);
  }
};
REGISTER_TENSORRT_PLUGIN(MeanCreator);
}  // namespace frge_mean
