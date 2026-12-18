// E02, fixed C=16 FSA+outer residual. TensorRT 8.5 IPluginV2DynamicExt ABI v1.
// Parameters are passed by value to kernels: no context-owned device resources.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstring>
#include <new>
#include <string>
using namespace nvinfer1;
struct Params {
  float v[97];
};  // hori low/high+1, vert low/high+1, beta, gamma, alpha
template <class T>
__device__ float val(T x) {
  return float(x);
}
template <class T>
__device__ float rnd(float x) {
  return val(T(x));
}
__device__ int reflect(int i, int n) {
  return i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i);
}
template <class T>
__global__ void horizontal(const T* x, T* u, int count, int h, int w,
                           Params p) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int col = i % w, base = i - col, c = (i / (h * w)) % 16;
  float sum = 0;
#pragma unroll
  for (int k = -3; k <= 3; k++) sum += val(x[base + reflect(col + k, w)]);
  float low = rnd<T>(sum / 7.0f), high = rnd<T>(val(x[i]) - low);
  float a = rnd<T>(rnd<T>(p.v[c]) * low),
        b = rnd<T>(rnd<T>(p.v[16 + c]) * high);
  u[i] = T(a + b);
}
template <class T>
__global__ void vertical(const T* x, const T* u, T* y, int count, int h, int w,
                         Params p) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int row = (i / w) % h, base = i - row * w, c = (i / (h * w)) % 16;
  float sum = 0;
#pragma unroll
  for (int k = -3; k <= 3; k++) sum += val(u[base + reflect(row + k, h) * w]);
  float low = rnd<T>(sum / 7.0f), high = rnd<T>(val(u[i]) - low);
  float a = rnd<T>(rnd<T>(p.v[32 + c]) * low),
        b = rnd<T>(rnd<T>(p.v[48 + c]) * high);
  float v = rnd<T>(a + b);
  float beta = rnd<T>(val(x[i]) * rnd<T>(p.v[64 + c]));
  float gamma = rnd<T>(v * rnd<T>(p.v[80 + c]));
  // Parent TRT fuses its last Add/Mul/Add in a pointwise expression.
  y[i] = T(val(x[i]) + (beta + gamma) * p.v[96]);
}
#ifdef IAT_FSA_HALF2
// Even-width vector path: each lane retains the scalar path's rounding points.
__global__ void horizontal2(const __half* x, __half2* u, int count, int h,
                            int w, Params p) {
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= count / 2) return;
  int i = q * 2, col = i % w, base = i - col, c = (i / (h * w)) % 16;
  float a = 0, b = 0;
#pragma unroll
  for (int k = -3; k <= 3; k++) {
    a += __half2float(x[base + reflect(col + k, w)]);
    b += __half2float(x[base + reflect(col + 1 + k, w)]);
  }
  __half2 low = __floats2half2_rn(a / 7.f, b / 7.f);
  __half2 high = __hsub2(reinterpret_cast<const __half2*>(x)[q], low);
  u[q] = __hadd2(__hmul2(__float2half2_rn(p.v[c]), low),
                 __hmul2(__float2half2_rn(p.v[16 + c]), high));
}
__global__ void vertical2(const __half2* x, const __half2* u, __half2* y,
                          int count, int h, int w, Params p) {
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= count / 2) return;
  int row = (q / (w / 2)) % h, base = q - row * (w / 2),
      c = (q / (h * (w / 2))) % 16;
  float a = 0, b = 0;
#pragma unroll
  for (int k = -3; k <= 3; k++) {
    float2 v = __half22float2(u[base + reflect(row + k, h) * (w / 2)]);
    a += v.x;
    b += v.y;
  }
  __half2 low = __floats2half2_rn(a / 7.f, b / 7.f), high = __hsub2(u[q], low);
  __half2 v = __hadd2(__hmul2(__float2half2_rn(p.v[32 + c]), low),
                      __hmul2(__float2half2_rn(p.v[48 + c]), high));
  float2 beta = __half22float2(__hmul2(x[q], __float2half2_rn(p.v[64 + c])));
  float2 gamma = __half22float2(__hmul2(v, __float2half2_rn(p.v[80 + c])));
  float2 orig = __half22float2(x[q]);
  y[q] = __floats2half2_rn(orig.x + (beta.x + gamma.x) * p.v[96],
                           orig.y + (beta.y + gamma.y) * p.v[96]);
}
#endif
static int launch(const void* x, void* y, void* tmp, int n, int h, int w,
                  bool half, Params p, cudaStream_t s) {
  if (n <= 0 || h < 4 || w < 4 || 1LL * n * 16 * h * w > INT_MAX) return 1;
  int count = n * 16 * h * w, blocks = (count + 255) / 256;
#ifdef IAT_FSA_HALF2
  if (half && w % 2 == 0) {
    int pairs = (count / 2 + 255) / 256;
    horizontal2<<<pairs, 256, 0, s>>>((const __half*)x, (__half2*)tmp, count, h,
                                      w, p);
    vertical2<<<pairs, 256, 0, s>>>((const __half2*)x, (const __half2*)tmp,
                                    (__half2*)y, count, h, w, p);
    return int(cudaPeekAtLastError());
  }
#endif
  if (half) {
    horizontal<<<blocks, 256, 0, s>>>((const __half*)x, (__half*)tmp, count, h,
                                      w, p);
    vertical<<<blocks, 256, 0, s>>>((const __half*)x, (const __half*)tmp,
                                    (__half*)y, count, h, w, p);
  } else {
    horizontal<<<blocks, 256, 0, s>>>((const float*)x, (float*)tmp, count, h, w,
                                      p);
    vertical<<<blocks, 256, 0, s>>>((const float*)x, (const float*)tmp,
                                    (float*)y, count, h, w, p);
  }
  return int(cudaPeekAtLastError());
}
extern "C" int fsa_launch(const void* x, void* y, void* tmp, int n, int h,
                          int w, int half, const float* weights, void* stream) {
  Params p;
  std::memcpy(p.v, weights, sizeof(p.v));
  return launch(x, y, tmp, n, h, w, half != 0, p, (cudaStream_t)stream);
}
class FsaPlugin final : public IPluginV2DynamicExt {
  Params p_;
  std::string ns_;
  bool valid_ = true;

 public:
  explicit FsaPlugin(Params p) : p_(p) {}
  const char* getPluginType() const noexcept override {
    return "IatFsaResidual";
  }
  const char* getPluginVersion() const noexcept override { return "1"; }
  int getNbOutputs() const noexcept override { return 1; }
  int initialize() noexcept override { return valid_ ? 0 : 1; }
  void terminate() noexcept override {}
  void destroy() noexcept override { delete this; }
  void setPluginNamespace(const char* s) noexcept override {
    try {
      ns_ = s ? s : "";
    } catch (...) {
      valid_ = false;
    }
  }
  const char* getPluginNamespace() const noexcept override {
    return ns_.c_str();
  }
  IPluginV2DynamicExt* clone() const noexcept override {
    try {
      return new FsaPlugin(*this);
    } catch (...) {
      return nullptr;
    }
  }
  size_t getSerializationSize() const noexcept override {
    return sizeof(Params) + sizeof(uint32_t);
  }
  void serialize(void* b) const noexcept override {
    uint32_t magic = 0x46534131;
    std::memcpy(b, &magic, 4);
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
  bool supportsFormatCombination(int pos, const PluginTensorDesc* d, int ni,
                                 int no) noexcept override {
    return ni == 1 && no == 1 && pos >= 0 && pos < 2 &&
           d[pos].format == TensorFormat::kLINEAR &&
           (d[pos].type == DataType::kHALF ||
            d[pos].type == DataType::kFLOAT) &&
           (pos == 0 || d[1].type == d[0].type);
  }
  void configurePlugin(const DynamicPluginTensorDesc* in, int ni,
                       const DynamicPluginTensorDesc*,
                       int no) noexcept override {
    valid_ = ni == 1 && no == 1 && in[0].desc.dims.nbDims == 4 &&
             in[0].desc.dims.d[1] == 16;
  }
  size_t getWorkspaceSize(const PluginTensorDesc* in, int,
                          const PluginTensorDesc*,
                          int) const noexcept override {
    size_t n = 1;
    for (int i = 0; i < 4; i++) {
      if (in[0].dims.d[i] <= 0) return 0;
      n *= in[0].dims.d[i];
    }
    return n * (in[0].type == DataType::kHALF ? 2 : 4);
  }
  int enqueue(const PluginTensorDesc* in, const PluginTensorDesc*,
              const void* const* x, void* const* y, void* tmp,
              cudaStream_t s) noexcept override {
    if (!valid_ || !tmp) return 1;
    const auto& d = in[0].dims;
    return launch(x[0], y[0], tmp, d.d[0], d.d[2], d.d[3],
                  in[0].type == DataType::kHALF, p_, s);
  }
  void attachToContext(cudnnContext*, cublasContext*,
                       IGpuAllocator*) noexcept override {}
  void detachFromContext() noexcept override {}
};
class FsaCreator final : public IPluginCreator {
  PluginField field_{"weights", nullptr, PluginFieldType::kFLOAT32, 97};
  PluginFieldCollection fields_{1, &field_};
  std::string ns_;

 public:
  const char* getPluginName() const noexcept override {
    return "IatFsaResidual";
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
                          const PluginFieldCollection* f) noexcept override {
    try {
      for (int i = 0; i < f->nbFields; i++)
        if (std::strcmp(f->fields[i].name, "weights") == 0 &&
            f->fields[i].type == PluginFieldType::kFLOAT32 &&
            f->fields[i].length == 97 && f->fields[i].data) {
          Params p;
          std::memcpy(&p, f->fields[i].data, sizeof(p));
          auto* out = new FsaPlugin(p);
          out->setPluginNamespace(ns_.c_str());
          return out;
        }
    } catch (...) {
    }
    return nullptr;
  }
  IPluginV2* deserializePlugin(const char*, const void* data,
                               size_t size) noexcept override {
    if (!data || size != sizeof(Params) + 4) return nullptr;
    uint32_t magic;
    std::memcpy(&magic, data, 4);
    if (magic != 0x46534131) return nullptr;
    try {
      Params p;
      std::memcpy(&p, (const char*)data + 4, sizeof(p));
      auto* out = new FsaPlugin(p);
      out->setPluginNamespace(ns_.c_str());
      return out;
    } catch (...) {
      return nullptr;
    }
  }
};
REGISTER_TENSORRT_PLUGIN(FsaCreator);
