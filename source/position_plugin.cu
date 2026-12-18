// Fixed-checkpoint FRGE positional DW3 + residual, TRT 8.5 ABI.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

namespace frge_pos_v1 {
using namespace nvinfer1;
struct Coeff {
  __half w[144], b[16];
};
static_assert(sizeof(Coeff) == 320, "unexpected half layout");
constexpr uint32_t MAGIC = 0x44573332u;
__device__ __forceinline__ __half tail(float x, __half b, __half skip) {
  return __hadd(__hadd(__float2half_rn(x), b), skip);
}
__global__ void pos(const __half* x, __half* y, int h, int w, Coeff p) {
  int col = 2 * (blockIdx.x * blockDim.x + threadIdx.x),
      row = blockIdx.y * blockDim.y + threadIdx.y, c = blockIdx.z;
  if (row >= h || col >= w) return;
  const int base = c * h * w;
  float a = 0, b = 0;
#pragma unroll
  for (int dy = -1; dy <= 1; ++dy) {
    int ry = row + dy;
#pragma unroll
    for (int dx = -1; dx <= 1; ++dx) {
      int cx = col + dx;
      float k = __half2float(p.w[c * 9 + (dy + 1) * 3 + dx + 1]);
      if (ry >= 0 && ry < h) {
        if (cx >= 0 && cx < w)
          a = __fmaf_rn(__half2float(x[base + ry * w + cx]), k, a);
        if (cx + 1 >= 0 && cx + 1 < w)
          b = __fmaf_rn(__half2float(x[base + ry * w + cx + 1]), k, b);
      }
    }
  }
  int i = base + row * w + col;
  y[i] = tail(a, p.b[c], x[i]);
  if (col + 1 < w) y[i + 1] = tail(b, p.b[c], x[i + 1]);
}
class Position final : public IPluginV2DynamicExt {
  Coeff p_;
  std::string ns_;

 public:
  explicit Position(Coeff p) : p_(p) {}
  const char* getPluginType() const noexcept override {
    return "FrgePositionDW3";
  }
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
  const char* getPluginNamespace() const noexcept override {
    return ns_.c_str();
  }
  IPluginV2DynamicExt* clone() const noexcept override {
    try {
      return new Position(*this);
    } catch (...) {
      return nullptr;
    }
  }
  size_t getSerializationSize() const noexcept override {
    return 4 + sizeof(p_);
  }
  void serialize(void* b) const noexcept override {
    std::memcpy(b, &MAGIC, 4);
    std::memcpy((char*)b + 4, &p_, sizeof(p_));
  }
  DataType getOutputDataType(int, const DataType* t,
                             int) const noexcept override {
    return t[0];
  }
  DimsExprs getOutputDimensions(int, const DimsExprs* d, int,
                                IExprBuilder&) noexcept override {
    return d[0];
  }
  bool supportsFormatCombination(int i, const PluginTensorDesc* d, int ni,
                                 int no) noexcept override {
    return ni == 1 && no == 1 && i >= 0 && i < 2 &&
           d[i].format == TensorFormat::kLINEAR && d[i].type == DataType::kHALF;
  }
  void configurePlugin(const DynamicPluginTensorDesc*, int,
                       const DynamicPluginTensorDesc*, int) noexcept override {}
  size_t getWorkspaceSize(const PluginTensorDesc*, int, const PluginTensorDesc*,
                          int) const noexcept override {
    return 0;
  }
  int enqueue(const PluginTensorDesc* in, const PluginTensorDesc*,
              const void* const* x, void* const* y, void*,
              cudaStream_t stream) noexcept override {
    const auto& d = in[0].dims;
    int h = d.d[2], w = d.d[3];
    if (d.nbDims != 4 || d.d[0] != 1 || d.d[1] != 16 || h <= 0 || w <= 0 ||
        int64_t(h) * w > INT_MAX / 16)
      return 1;
    pos<<<dim3((w + 63) / 64, (h + 7) / 8, 16), dim3(32, 8), 0, stream>>>(
        (const __half*)x[0], (__half*)y[0], h, w, p_);
    return cudaPeekAtLastError() != cudaSuccess;
  }
  void attachToContext(cudnnContext*, cublasContext*,
                       IGpuAllocator*) noexcept override {}
  void detachFromContext() noexcept override {}
};
class PositionCreator final : public IPluginCreator {
  PluginField f_{"weights", nullptr, PluginFieldType::kFLOAT32, 160};
  PluginFieldCollection fields_{1, &f_};
  std::string ns_;
  IPluginV2* make(Coeff p) noexcept {
    try {
      auto* x = new Position(p);
      x->setPluginNamespace(ns_.c_str());
      return x;
    } catch (...) {
      return nullptr;
    }
  }

 public:
  const char* getPluginName() const noexcept override {
    return "FrgePositionDW3";
  }
  const char* getPluginVersion() const noexcept override { return "1"; }
  const PluginFieldCollection* getFieldNames() noexcept override {
    return &fields_;
  }
  void setPluginNamespace(const char* s) noexcept override {
    try {
      ns_ = s ? s : "";
    } catch (...) {
    }
  }
  const char* getPluginNamespace() const noexcept override {
    return ns_.c_str();
  }
  IPluginV2* createPlugin(const char*,
                          const PluginFieldCollection* fs) noexcept override {
    if (!fs) return nullptr;
    for (int i = 0; i < fs->nbFields; i++) {
      const auto& f = fs->fields[i];
      if (!f.name || std::strcmp(f.name, "weights") ||
          f.type != PluginFieldType::kFLOAT32 || f.length != 160 || !f.data)
        continue;
      Coeff p;
      const float* v = (const float*)f.data;
      for (int j = 0; j < 160; j++) {
        if (!std::isfinite(v[j]) || std::abs(v[j]) > 65504) return nullptr;
        (j < 144 ? p.w[j] : p.b[j - 144]) = __float2half_rn(v[j]);
      }
      return make(p);
    }
    return nullptr;
  }
  IPluginV2* deserializePlugin(const char*, const void* buf,
                               size_t n) noexcept override {
    if (!buf || n != 4 + sizeof(Coeff)) return nullptr;
    uint32_t m;
    std::memcpy(&m, buf, 4);
    if (m != MAGIC) return nullptr;
    Coeff p;
    std::memcpy(&p, (const char*)buf + 4, sizeof(p));
    return make(p);
  }
};
REGISTER_TENSORRT_PLUGIN(PositionCreator);
}  // namespace frge_pos_v1
