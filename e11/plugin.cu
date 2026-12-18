#define IAT_FSA_HALF2
#define IO_ROWS 2
#define IO_SHUFFLE 0
#include "../source/fsa_plugin.cu"
#include "position_v3.cu"
namespace e11 {
#include "kernels.cuh"
// Explicit kinds give a fresh serialization contract without changing old engines.
enum Kind { FsaPacked = 1, MulPacked = 2, Contrast = 3, Gate = 4, Vertical = 5, Both = 6 };
struct Config {
  uint32_t magic;
  int kind;
  Weights w;
};
constexpr uint32_t magic = 0x46524742;
bool valid(const Config& a) {
  if (a.magic != magic || a.kind < 1 || a.kind > 6) return false;
  for (float v : a.w.p)
    if (!std::isfinite(v) || fabsf(v) > 65504.f) return false;
  return a.kind != MulPacked || a.w.p[176] == 1.f;
}
class Op final : public IPluginV2DynamicExt {
  Config cfg;
  std::string ns;

 public:
  explicit Op(Config p) : cfg(p) {}
  const char* getPluginType() const noexcept override { return "FrgeLocal11"; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  int getNbOutputs() const noexcept override { return 1; }
  int initialize() noexcept override { return valid(cfg) ? 0 : 1; }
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
    int k = cfg.kind;
    bool packed = k == Gate || k == Contrast || (i == ni && k != Vertical);
    return ni == (k == MulPacked ? 3
                  : k == Gate    ? 2
                                 : 1) &&
           no == 1 && i >= 0 && i <= ni &&
           d[i].format == (packed ? TensorFormat::kHWC8 : TensorFormat::kLINEAR) &&
           d[i].type == DataType::kHALF;
  }
  void configurePlugin(const DynamicPluginTensorDesc*, int, const DynamicPluginTensorDesc*,
                       int) noexcept override {}
  size_t getWorkspaceSize(const PluginTensorDesc* in, int, const PluginTensorDesc*,
                          int) const noexcept override {
    int k = cfg.kind;
    if (k != FsaPacked && k != Vertical && k != Both) return 0;
    return size_t(32) * in[0].dims.d[2] * in[0].dims.d[3];
  }
  int enqueue(const PluginTensorDesc* in, const PluginTensorDesc*, const void* const* x,
              void* const* y, void* tmp, cudaStream_t s) noexcept override {
    const auto& d = in[0].dims;
    int h = d.d[2], w = d.d[3], k = cfg.kind;
    if (d.nbDims != 4 || d.d[0] != 1 || d.d[1] != 16 || h < 4 || w < 4 || w % 2 ||
        int64_t(h) * w > INT_MAX / 32)
      return 1;
    auto shape = [&](int i, int c, int a, int b) {
      auto z = in[i].dims;
      return z.nbDims == 4 && z.d[0] == 1 && z.d[1] == c && z.d[2] == a && z.d[3] == b;
    };
    dim3 block(16, 16);
    int tiles = (w + 31) / 32;
    if (k == Gate) {
      if (!shape(1, 1, h, w)) return 1;
      gate<<<(h * w * 2 + 255) / 256, 256, 0, s>>>((const float4*)x[0], (const H*)x[1],
                                                   (float4*)y[0], h * w);
    } else if (k == Contrast) {
      contrast<4><<<dim3(tiles, (h + 3) / 4), 256, 0, s>>>((const V*)x[0], (V*)y[0], h, w);
    } else if (k == MulPacked) {
      if (!shape(1, 16, 1, 1) || !shape(2, 16, h, w)) return 1;
      frge_pos_v3::Coeff p;
      p.outer = 1;
      for (int j = 0; j < 176; j++)
        (j < 144   ? p.w[j]
         : j < 160 ? p.b[j - 144]
                   : p.shift[j - 160]) = __float2half_rn(cfg.w.p[j]);
      mulPacked<<<dim3(tiles, (h + 1) / 2), block, 0, s>>>((const H*)x[0], (const H*)x[1],
                                                           (const H*)x[2], (H*)y[0], h, w, p);
    } else {
      if (!tmp) return 1;
      Params p;
      std::memcpy(p.v, cfg.w.p, sizeof(p.v));
      horizontal2<<<(h * w * 8 + 255) / 256, 256, 0, s>>>((const H*)x[0], (V*)tmp, h * w * 16, h, w,
                                                          p);
      if (k == FsaPacked)
        verticalRows<1, true>
            <<<dim3(tiles, h), block, 0, s>>>((const V*)x[0], (const V*)tmp, (H*)y[0], h, w, p);
      if (k == Vertical)
        verticalRows<4, false><<<dim3(tiles, (h + 3) / 4), block, 0, s>>>(
            (const V*)x[0], (const V*)tmp, (H*)y[0], h, w, p);
      if (k == Both)
        verticalRows<4, true><<<dim3(tiles, (h + 3) / 4), block, 0, s>>>(
            (const V*)x[0], (const V*)tmp, (H*)y[0], h, w, p);
    }
    return cudaPeekAtLastError() != cudaSuccess;
  }
  void attachToContext(cudnnContext*, cublasContext*, IGpuAllocator*) noexcept override {}
  void detachFromContext() noexcept override {}
};
class Creator final : public IPluginCreator {
  PluginField field{"values", nullptr, PluginFieldType::kFLOAT32, 178};
  PluginFieldCollection fields{1, &field};
  std::string ns;
  IPluginV2* make(Config p) noexcept {
    if (!valid(p)) return nullptr;
    try {
      auto o = new Op(p);
      o->setPluginNamespace(ns.c_str());
      return o;
    } catch (...) {
      return nullptr;
    }
  }

 public:
  const char* getPluginName() const noexcept override { return "FrgeLocal11"; }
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
      auto f = fs->fields[i];
      if (!f.name || std::strcmp(f.name, "values") || f.type != PluginFieldType::kFLOAT32 ||
          f.length != 178 || !f.data)
        continue;
      auto v = (const float*)f.data;
      if (!(v[0] >= 1 && v[0] <= 6) || int(v[0]) != v[0]) return nullptr;
      Config p{magic, int(v[0]), {}};
      std::memcpy(p.w.p, v + 1, sizeof(p.w.p));
      return make(p);
    }
    return nullptr;
  }
  IPluginV2* deserializePlugin(const char*, const void* b, size_t n) noexcept override {
    if (!b || n != sizeof(Config)) return nullptr;
    Config p;
    std::memcpy(&p, b, n);
    return make(p);
  }
};
REGISTER_TENSORRT_PLUGIN(Creator);
}  // namespace e11
