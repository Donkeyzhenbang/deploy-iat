// Build as one library with the E11 plugins. TRT 8.5, sm_87.
#include "../e11/plugin.cu"
namespace paired {
using namespace nvinfer1;
using namespace frge_pos_v3;
struct Params {
  uint32_t magic;
  Coeff weights[2];
};
constexpr uint32_t magic = 0x50414952;
// Each channel group multiplies one implicit [pixels,9] patch matrix
// with [9,2]. Preserve the original independent FP32 dot product order.
template <int R>
__global__ void twin(const __half* x, const __half* da, const __half* db, __half* ya, __half* yb,
                     int h, int w, Params p) {
  int c = blockIdx.z, col = (blockIdx.x * 32 + threadIdx.x) * 2;
  int row = (blockIdx.y * blockDim.y + threadIdx.y) * R;
  if (col >= w) return;
  int base = c * h * w;
  float a[2][R] = {}, b[2][R] = {};
  __half2 center[R];
#pragma unroll
  for (int t = -1; t <= R; t++) {
    int r = row + t, i = base + r * w + col;
    bool ok = r >= 0 && r < h;
    __half2 v = ok ? *reinterpret_cast<const __half2*>(x + i) : __float2half2_rn(0);
    if (t >= 0 && t < R) center[t] = v;
    float2 z = __half22float2(v);
    float l = ok && col > 0 ? __half2float(x[i - 1]) : 0;
    float u = ok && col + 2 < w ? __half2float(x[i + 2]) : 0;
#pragma unroll
    for (int j = 0; j < R; j++) {
      int k = t - j + 1;
      if (k < 0 || k > 2) continue;
#pragma unroll
      for (int m = 0; m < 2; m++) {
        const __half* f = p.weights[m].w + c * 9 + k * 3;
        float f0 = __half2float(f[0]), f1 = __half2float(f[1]), f2 = __half2float(f[2]);
        a[m][j] = __fmaf_rn(z.y, f2, __fmaf_rn(z.x, f1, __fmaf_rn(l, f0, a[m][j])));
        b[m][j] = __fmaf_rn(u, f2, __fmaf_rn(z.y, f1, __fmaf_rn(z.x, f0, b[m][j])));
      }
    }
  }
#pragma unroll
  for (int m = 0; m < 2; m++) {
    auto delta = (m ? db : da)[c];
#pragma unroll
    for (int j = 0; j < R; j++)
      if (row + j < h) {
        int i = base + (row + j) * w + col;
        auto l = tail<false>(a[m][j], __low2half(center[j]), i, c, p.weights[m], delta, nullptr);
        auto r =
            tail<false>(b[m][j], __high2half(center[j]), i + 1, c, p.weights[m], delta, nullptr);
        *reinterpret_cast<__half2*>((m ? yb : ya) + i) = __halves2half2(l, r);
      }
  }
}
class Op final : public IPluginV2DynamicExt {
  Params cfg;
  std::string ns;

 public:
  explicit Op(Params a) : cfg(a) {}
  const char* getPluginType() const noexcept override { return "FrgeTwinDW"; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  int getNbOutputs() const noexcept override { return 2; }
  int initialize() noexcept override { return 0; }
  void terminate() noexcept override {}
  void destroy() noexcept override { delete this; }
  void setPluginNamespace(const char* s) noexcept override {
    try {
      ns = s ? s : "";
    } catch (...) {
    }
  }
  const char* getPluginNamespace() const noexcept override { return ns.c_str(); }
  IPluginV2DynamicExt* clone() const noexcept override {
    try {
      return new Op(*this);
    } catch (...) {
      return nullptr;
    }
  }
  size_t getSerializationSize() const noexcept override { return sizeof(cfg); }
  void serialize(void* b) const noexcept override { std::memcpy(b, &cfg, sizeof(cfg)); }
  DataType getOutputDataType(int, const DataType* t, int) const noexcept override { return t[0]; }
  DimsExprs getOutputDimensions(int, const DimsExprs* d, int, IExprBuilder&) noexcept override {
    return d[0];
  }
  bool supportsFormatCombination(int i, const PluginTensorDesc* d, int ni,
                                 int no) noexcept override {
    return ni == 3 && no == 2 && i >= 0 && i < 5 && d[i].format == TensorFormat::kLINEAR &&
           d[i].type == DataType::kHALF;
  }
  void configurePlugin(const DynamicPluginTensorDesc*, int, const DynamicPluginTensorDesc*,
                       int) noexcept override {}
  size_t getWorkspaceSize(const PluginTensorDesc*, int, const PluginTensorDesc*,
                          int) const noexcept override {
    return 0;
  }
  int enqueue(const PluginTensorDesc* in, const PluginTensorDesc*, const void* const* x,
              void* const* y, void*, cudaStream_t s) noexcept override {
    auto z = in[0].dims;
    if (z.nbDims != 4 || z.d[0] != 1 || z.d[1] != 16) return 1;
    int h = z.d[2], w = z.d[3];
    if (h <= 0 || w <= 0 || w % 2 || h > 65535 || int64_t(w) * h > INT_MAX / 32) return 1;
    for (int i = 1; i <= 2; i++) {
      auto v = in[i].dims;
      if (v.nbDims != 4 || v.d[0] != 1 || v.d[1] != 16 || v.d[2] != 1 || v.d[3] != 1) return 1;
    }
    constexpr int R = 2;
    twin<R><<<dim3((w + 63) / 64, (h + 8 * R - 1) / (8 * R), 16), dim3(32, 8), 0, s>>>(
        (const __half*)x[0], (const __half*)x[1], (const __half*)x[2], (__half*)y[0], (__half*)y[1],
        h, w, cfg);
    return cudaPeekAtLastError() != cudaSuccess;
  }
  void attachToContext(cudnnContext*, cublasContext*, IGpuAllocator*) noexcept override {}
  void detachFromContext() noexcept override {}
};
class Creator final : public IPluginCreator {
  PluginField f{"weights", nullptr, PluginFieldType::kFLOAT32, 354};
  PluginFieldCollection fields{1, &f};
  std::string ns;
  IPluginV2* make(Params p) noexcept {
    if (p.magic != magic || p.weights[0].outer || p.weights[1].outer) return nullptr;
    try {
      auto o = new Op(p);
      o->setPluginNamespace(ns.c_str());
      return o;
    } catch (...) {
      return nullptr;
    }
  }

 public:
  const char* getPluginName() const noexcept override { return "FrgeTwinDW"; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  const PluginFieldCollection* getFieldNames() noexcept override { return &fields; }
  void setPluginNamespace(const char* s) noexcept override {
    try {
      ns = s ? s : "";
    } catch (...) {
    }
  }
  const char* getPluginNamespace() const noexcept override { return ns.c_str(); }
  IPluginV2* createPlugin(const char*, const PluginFieldCollection* fs) noexcept override {
    if (!fs) return nullptr;
    for (int i = 0; i < fs->nbFields; i++) {
      auto t = fs->fields[i];
      if (!t.name || std::strcmp(t.name, "weights") || t.type != PluginFieldType::kFLOAT32 ||
          t.length != 354 || !t.data)
        continue;
      Params p{};
      p.magic = magic;
      for (int m = 0; m < 2; m++) {
        auto& a = p.weights[m];
        auto v = (const float*)t.data + m * 177;
        if (v[176] != 0) return nullptr;
        for (int j = 0; j < 176; j++) {
          if (!std::isfinite(v[j]) || std::abs(v[j]) > 65504) return nullptr;
          (j < 144 ? a.w[j] : j < 160 ? a.b[j - 144] : a.shift[j - 160]) = __float2half_rn(v[j]);
        }
      }
      return make(p);
    }
    return nullptr;
  }
  IPluginV2* deserializePlugin(const char*, const void* b, size_t n) noexcept override {
    if (!b || n != sizeof(Params)) return nullptr;
    Params p;
    std::memcpy(&p, b, n);
    return make(p);
  }
};
REGISTER_TENSORRT_PLUGIN(Creator);
}  // namespace paired
