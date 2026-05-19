/*
 * TensorRT Dynamic Plugin for Fused Window Attention / Linear Projection
 *
 * Registers two plugins:
 *   1. "FusedWinAttn" - full attention fusion (QKV + softmax + weighted sum)
 *   2. "FusedLinearProj" - linear projection fusion (MatMul + Mul + Add)
 */
#include "NvInfer.h"
#include "NvInferPlugin.h"
#include <cstring>
#include <string>
#include <vector>
#include <cuda_fp16.h>

using namespace nvinfer1;

// Forward declarations
extern "C" {
void launch_fused_window_attn(
    const void* input, void* output,
    const void* weight, const void* gamma, const void* bias,
    int B, int total_HW, int C, int H, int W, int win_size,
    cudaStream_t stream);

void launch_fused_linear_proj(
    const void* input, void* output,
    const void* weight, const void* gamma, const void* bias,
    int total_tokens, int C, int OC, int H, int W, int win_size,
    cudaStream_t stream);
}

// ============================ FusedLinearProj Plugin ============================
class FusedLinearProjPlugin : public IPluginV2DynamicExt {
    std::string mNamespace;
    int mInC, mOutC, mWinSize;
    int mWeightCount, mGammaCount, mBiasCount;

    // GPU weights
    void *mWeightDev, *mGammaDev, *mBiasDev;
    std::vector<char> mWeightHost, mGammaHost, mBiasHost;

public:
    FusedLinearProjPlugin(const void* w, size_t ws, const void* g, size_t gs,
                          const void* b, size_t bs, int inC, int outC, int winSz)
        : mInC(inC), mOutC(outC), mWinSize(winSz),
          mWeightCount((int)(ws/2)), mGammaCount((int)(gs/2)), mBiasCount((int)(bs/2)),
          mWeightDev(nullptr), mGammaDev(nullptr), mBiasDev(nullptr)
    {
        mWeightHost.assign((char*)w, (char*)w + ws);
        mGammaHost.assign((char*)g, (char*)g + gs);
        mBiasHost.assign((char*)b, (char*)b + bs);
        cudaMalloc(&mWeightDev, ws); cudaMemcpy(mWeightDev, w, ws, cudaMemcpyHostToDevice);
        cudaMalloc(&mGammaDev, gs);  cudaMemcpy(mGammaDev, g, gs, cudaMemcpyHostToDevice);
        cudaMalloc(&mBiasDev, bs);   cudaMemcpy(mBiasDev, b, bs, cudaMemcpyHostToDevice);
    }

    FusedLinearProjPlugin(const void* data, size_t length) {
        const char* d = (const char*)data;
        mInC = *(int*)d; d += sizeof(int);
        mOutC = *(int*)d; d += sizeof(int);
        mWinSize = *(int*)d; d += sizeof(int);
        mWeightCount = *(int*)d; d += sizeof(int);
        mGammaCount = *(int*)d; d += sizeof(int);
        mBiasCount = *(int*)d; d += sizeof(int);
        size_t ws = mWeightCount * sizeof(__half);
        size_t gs = mGammaCount * sizeof(__half);
        size_t bs = mBiasCount * sizeof(__half);
        mWeightHost.assign(d, d + ws); d += ws;
        mGammaHost.assign(d, d + gs); d += gs;
        mBiasHost.assign(d, d + bs);
        cudaMalloc(&mWeightDev, ws); cudaMemcpy(mWeightDev, mWeightHost.data(), ws, cudaMemcpyHostToDevice);
        cudaMalloc(&mGammaDev, gs);  cudaMemcpy(mGammaDev, mGammaHost.data(), gs, cudaMemcpyHostToDevice);
        cudaMalloc(&mBiasDev, bs);   cudaMemcpy(mBiasDev, mBiasHost.data(), bs, cudaMemcpyHostToDevice);
    }

    ~FusedLinearProjPlugin() {
        if (mWeightDev) cudaFree(mWeightDev);
        if (mGammaDev) cudaFree(mGammaDev);
        if (mBiasDev) cudaFree(mBiasDev);
    }

    // IPluginV2DynamicExt
    IPluginV2DynamicExt* clone() const noexcept override {
        auto* p = new FusedLinearProjPlugin(
            mWeightHost.data(), mWeightHost.size(),
            mGammaHost.data(), mGammaHost.size(),
            mBiasHost.data(), mBiasHost.size(),
            mInC, mOutC, mWinSize);
        p->setPluginNamespace(mNamespace.c_str());
        return p;
    }

    DimsExprs getOutputDimensions(int idx, const DimsExprs* inputs, int nbInputs, IExprBuilder& eb) noexcept override {
        // inputs[0]=feature map, inputs[1:3]=weights (constant, ignored for dims)
        DimsExprs out;
        out.nbDims = 3;
        out.d[0] = inputs[0].d[0];
        out.d[1] = inputs[0].d[1];
        out.d[2] = eb.constant(mOutC);
        return out;
    }

    bool supportsFormatCombination(int pos, const PluginTensorDesc* inOut, int nbInputs, int nbOutputs) noexcept override {
        // All inputs/outputs: FP16, kLINEAR
        bool type_ok = inOut[pos].type == DataType::kHALF;
        bool fmt_ok = (inOut[pos].format == TensorFormat::kLINEAR ||
                       inOut[pos].format == TensorFormat::kHWC);
        return type_ok && fmt_ok;
    }

    void configurePlugin(const DynamicPluginTensorDesc* in, int nbInputs,
                         const DynamicPluginTensorDesc* out, int nbOutputs) noexcept override {
        // nbInputs=4: input feature map + weight + gamma + bias
        // TRT should constant-fold the weight inputs. If not, copy from configurePlugin.
        if (nbInputs >= 4) {
            mInC = in[0].desc.dims.d[2];   // actual input channels
            mOutC = out[0].desc.dims.d[2]; // actual output channels
        }
    }

    size_t getWorkspaceSize(const PluginTensorDesc* inputs, int nbInputs,
                            const PluginTensorDesc* outputs, int nbOutputs) const noexcept override { return 0; }

    int enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept override {
        int B = inputDesc[0].dims.d[0];
        int HW = inputDesc[0].dims.d[1];
        // inputs[1,2,3] are the constant weight tensors (already on GPU)
        launch_fused_linear_proj(
            inputs[0], outputs[0],
            inputs[1], inputs[2], inputs[3],  // weights are passed as tensor inputs
            B * HW, mInC, mOutC, 0, 0, mWinSize, stream);
        return 0;
    }

    // Serialization
    size_t getSerializationSize() const noexcept override {
        return 6 * sizeof(int) + mWeightHost.size() + mGammaHost.size() + mBiasHost.size();
    }

    void serialize(void* buffer) const noexcept override {
        char* d = (char*)buffer;
        *(int*)d = mInC; d += sizeof(int);
        *(int*)d = mOutC; d += sizeof(int);
        *(int*)d = mWinSize; d += sizeof(int);
        *(int*)d = mWeightCount; d += sizeof(int);
        *(int*)d = mGammaCount; d += sizeof(int);
        *(int*)d = mBiasCount; d += sizeof(int);
        memcpy(d, mWeightHost.data(), mWeightHost.size()); d += mWeightHost.size();
        memcpy(d, mGammaHost.data(), mGammaHost.size()); d += mGammaHost.size();
        memcpy(d, mBiasHost.data(), mBiasHost.size());
    }

    // Other required overrides
    const char* getPluginType() const noexcept override { return "FusedLinearProj"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    int getNbOutputs() const noexcept override { return 1; }
    int initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    void destroy() noexcept override { delete this; }
    void setPluginNamespace(const char* ns) noexcept override { mNamespace = ns; }
    const char* getPluginNamespace() const noexcept override { return mNamespace.c_str(); }
    DataType getOutputDataType(int idx, const DataType* inputTypes, int nbInputs) const noexcept override { return DataType::kHALF; }
};

// ============================ FusedWinAttn Plugin ============================
class FusedWinAttnPlugin : public IPluginV2DynamicExt {
    std::string mNamespace;
    int mInC, mWinSize;
    int mWeightCount, mGammaCount, mBiasCount;
    void *mWeightDev, *mGammaDev, *mBiasDev;
    std::vector<char> mWeightHost, mGammaHost, mBiasHost;

public:
    FusedWinAttnPlugin(const void* w, size_t ws, const void* g, size_t gs,
                       const void* b, size_t bs, int inC, int winSz)
        : mInC(inC), mWinSize(winSz),
          mWeightCount((int)(ws/2)), mGammaCount((int)(gs/2)), mBiasCount((int)(bs/2)),
          mWeightDev(nullptr), mGammaDev(nullptr), mBiasDev(nullptr)
    {
        mWeightHost.assign((char*)w, (char*)w + ws);
        mGammaHost.assign((char*)g, (char*)g + gs);
        mBiasHost.assign((char*)b, (char*)b + bs);
        cudaMalloc(&mWeightDev, ws); cudaMemcpy(mWeightDev, w, ws, cudaMemcpyHostToDevice);
        cudaMalloc(&mGammaDev, gs);  cudaMemcpy(mGammaDev, g, gs, cudaMemcpyHostToDevice);
        cudaMalloc(&mBiasDev, bs);   cudaMemcpy(mBiasDev, b, bs, cudaMemcpyHostToDevice);
    }

    FusedWinAttnPlugin(const void* data, size_t length) {
        const char* d = (const char*)data;
        mInC = *(int*)d; d += sizeof(int);
        mWinSize = *(int*)d; d += sizeof(int);
        mWeightCount = *(int*)d; d += sizeof(int);
        mGammaCount = *(int*)d; d += sizeof(int);
        mBiasCount = *(int*)d; d += sizeof(int);
        size_t ws = mWeightCount * sizeof(__half);
        size_t gs = mGammaCount * sizeof(__half);
        size_t bs = mBiasCount * sizeof(__half);
        mWeightHost.assign(d, d + ws); d += ws;
        mGammaHost.assign(d, d + gs); d += gs;
        mBiasHost.assign(d, d + bs);
        cudaMalloc(&mWeightDev, ws); cudaMemcpy(mWeightDev, mWeightHost.data(), ws, cudaMemcpyHostToDevice);
        cudaMalloc(&mGammaDev, gs);  cudaMemcpy(mGammaDev, mGammaHost.data(), gs, cudaMemcpyHostToDevice);
        cudaMalloc(&mBiasDev, bs);   cudaMemcpy(mBiasDev, mBiasHost.data(), bs, cudaMemcpyHostToDevice);
    }

    ~FusedWinAttnPlugin() {
        if (mWeightDev) cudaFree(mWeightDev);
        if (mGammaDev) cudaFree(mGammaDev);
        if (mBiasDev) cudaFree(mBiasDev);
    }

    IPluginV2DynamicExt* clone() const noexcept override {
        auto* p = new FusedWinAttnPlugin(
            mWeightHost.data(), mWeightHost.size(),
            mGammaHost.data(), mGammaHost.size(),
            mBiasHost.data(), mBiasHost.size(), mInC, mWinSize);
        p->setPluginNamespace(mNamespace.c_str());
        return p;
    }

    DimsExprs getOutputDimensions(int idx, const DimsExprs* inputs, int nbInputs, IExprBuilder& eb) noexcept override {
        DimsExprs out;
        out.nbDims = 3;
        for (int i = 0; i < 2; i++) out.d[i] = inputs[0].d[i];
        out.d[2] = eb.constant(mInC);
        return out;
    }

    bool supportsFormatCombination(int pos, const PluginTensorDesc* inOut, int nbInputs, int nbOutputs) noexcept override {
        bool type_ok = inOut[pos].type == DataType::kHALF;
        bool fmt_ok = (inOut[pos].format == TensorFormat::kLINEAR ||
                       inOut[pos].format == TensorFormat::kHWC);
        return type_ok && fmt_ok;
    }

    void configurePlugin(const DynamicPluginTensorDesc* in, int nbInputs,
                         const DynamicPluginTensorDesc* out, int nbOutputs) noexcept override {}

    size_t getWorkspaceSize(const PluginTensorDesc* inputs, int nbInputs,
                            const PluginTensorDesc* outputs, int nbOutputs) const noexcept override { return 0; }

    int enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept override {
        int B = inputDesc[0].dims.d[0];
        int HW = inputDesc[0].dims.d[1];
        // Infer H,W from HW and window size
        // Actually, we don't know exact H,W from just HW. Pass 0 for now and
        // use the linear projection path (which doesn't need spatial dims)
        launch_fused_window_attn(
            inputs[0], outputs[0],
            mWeightDev, mGammaDev, mBiasDev,
            B, HW, mInC, 0, 0, mWinSize, stream);
        return 0;
    }

    size_t getSerializationSize() const noexcept override {
        return 5 * sizeof(int) + mWeightHost.size() + mGammaHost.size() + mBiasHost.size();
    }

    void serialize(void* buffer) const noexcept override {
        char* d = (char*)buffer;
        *(int*)d = mInC; d += sizeof(int);
        *(int*)d = mWinSize; d += sizeof(int);
        *(int*)d = mWeightCount; d += sizeof(int);
        *(int*)d = mGammaCount; d += sizeof(int);
        *(int*)d = mBiasCount; d += sizeof(int);
        memcpy(d, mWeightHost.data(), mWeightHost.size()); d += mWeightHost.size();
        memcpy(d, mGammaHost.data(), mGammaHost.size()); d += mGammaHost.size();
        memcpy(d, mBiasHost.data(), mBiasHost.size());
    }

    const char* getPluginType() const noexcept override { return "FusedWinAttn"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    int getNbOutputs() const noexcept override { return 1; }
    int initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    void destroy() noexcept override { delete this; }
    void setPluginNamespace(const char* ns) noexcept override { mNamespace = ns; }
    const char* getPluginNamespace() const noexcept override { return mNamespace.c_str(); }
    DataType getOutputDataType(int idx, const DataType* inputTypes, int nbInputs) const noexcept override { return DataType::kHALF; }
};

// ============================ Plugin Creators ============================
namespace {

template<typename T>
class GenericPluginCreator : public IPluginCreator {
    std::string mNamespace;
    static PluginFieldCollection mFC;
    static std::vector<PluginField> mFields;
public:
    GenericPluginCreator() {}
    const char* getPluginName() const noexcept override { return "placeholder"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &mFC; }
    IPluginV2* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept override {
        fprintf(stderr, "[PLUGIN] createPlugin called: name=%s fields=%d\n", name, fc->nbFields);
        for (int i = 0; i < fc->nbFields; i++) {
            fprintf(stderr, "  field[%d]: name='%s' type=%d length=%d data=%p\n",
                    i, fc->fields[i].name, (int)fc->fields[i].type, fc->fields[i].length, fc->fields[i].data);
            if (strcmp(fc->fields[i].name, "plugin_data") == 0 && fc->fields[i].data) {
                fprintf(stderr, "  -> Creating plugin from %d bytes\n", fc->fields[i].length);
                return new T(fc->fields[i].data, fc->fields[i].length);
            }
        }
        fprintf(stderr, "[PLUGIN] No valid plugin_data field!\n");
        return nullptr;
    }
    IPluginV2* deserializePlugin(const char* name, const void* data, size_t length) noexcept override {
        fprintf(stderr, "[PLUGIN] deserializePlugin: name=%s data=%p len=%zu\n", name, data, length);
        if (data && length > 0) {
            return new T(data, length);
        }
        return nullptr;
    }
    void setPluginNamespace(const char* ns) noexcept override { mNamespace = ns; }
    const char* getPluginNamespace() const noexcept override { return mNamespace.c_str(); }
};

template<typename T> PluginFieldCollection GenericPluginCreator<T>::mFC = {};
template<typename T> std::vector<PluginField> GenericPluginCreator<T>::mFields = {};

// Specialize for each plugin type
class FusedLinearProjCreator : public GenericPluginCreator<FusedLinearProjPlugin> {
public:
    const char* getPluginName() const noexcept override { return "FusedLinearProj"; }
};

class FusedWinAttnCreator : public GenericPluginCreator<FusedWinAttnPlugin> {
public:
    const char* getPluginName() const noexcept override { return "FusedWinAttn"; }
};

// Auto-register via TRT macro (proper way for ONNX import)
REGISTER_TENSORRT_PLUGIN(FusedLinearProjCreator);
REGISTER_TENSORRT_PLUGIN(FusedWinAttnCreator);

} // anonymous namespace
