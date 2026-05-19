#ifndef FUSED_WINDOW_ATTN_PLUGIN_H
#define FUSED_WINDOW_ATTN_PLUGIN_H

#include "NvInfer.h"
#include <cuda_runtime_api.h>
#include <string>
#include <vector>

// Fused plugin: window_reshape -> transpose -> MatMul(weight) -> Mul(gamma) -> Add(bias) -> transpose -> reshape_back
// This fuses 7 ops into 1 kernel, saving intermediate tensor allocations and kernel launches
class FusedWindowAttnPlugin : public nvinfer1::IPluginV2DynamicExt {
public:
    FusedWindowAttnPlugin(const void* weightData, size_t weightSize,
                          const void* gammaData, size_t gammaSize,
                          const void* biasData, size_t biasSize,
                          int inChannels, int outChannels,
                          int windowSize);
    FusedWindowAttnPlugin(const void* data, size_t length);
    FusedWindowAttnPlugin() = delete;

    // IPluginV2
    const char* getPluginType() const noexcept override;
    const char* getPluginVersion() const noexcept override;
    int32_t getNbOutputs() const noexcept override;
    int32_t initialize() noexcept override;
    void terminate() noexcept override;
    size_t getSerializationSize() const noexcept override;
    void serialize(void* buffer) const noexcept override;
    void destroy() noexcept override;
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    const char* getPluginNamespace() const noexcept override;
    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override;

    // IPluginV2Ext
    nvinfer1::DataType getOutputDataType(int32_t index, const nvinfer1::DataType* inputTypes, int32_t nbInputs) const noexcept override;

    // IPluginV2DynamicExt
    nvinfer1::DimsExprs getOutputDimensions(int32_t outputIndex, const nvinfer1::DimsExprs* inputs, int32_t nbInputs, nvinfer1::IExprBuilder& exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, const nvinfer1::PluginTensorDesc* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override;
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* in, int32_t nbInputs, const nvinfer1::DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept override;
    size_t getWorkspaceSize(const nvinfer1::PluginTensorDesc* inputs, int32_t nbInputs, const nvinfer1::PluginTensorDesc* outputs, int32_t nbOutputs) const noexcept override;
    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc, const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept override;

private:
    std::string mNamespace;
    int mInChannels, mOutChannels, mWindowSize;

    // Weight data (kept in host memory, uploaded to GPU in enqueue)
    void* mWeightDev;
    void* mGammaDev;
    void* mBiasDev;
    size_t mWeightSize, mGammaSize, mBiasSize;

    // Pinned host copy for serialization
    std::vector<char> mWeightHost, mGammaHost, mBiasHost;
};

class FusedWindowAttnPluginCreator : public nvinfer1::IPluginCreator {
public:
    FusedWindowAttnPluginCreator();
    const char* getPluginName() const noexcept override;
    const char* getPluginVersion() const noexcept override;
    const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override;
    nvinfer1::IPluginV2* createPlugin(const char* name, const nvinfer1::PluginFieldCollection* fc) noexcept override;
    nvinfer1::IPluginV2* deserializePlugin(const char* name, const void* serialData, size_t serialLength) noexcept override;
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    const char* getPluginNamespace() const noexcept override;

private:
    static nvinfer1::PluginFieldCollection mFC;
    static std::vector<nvinfer1::PluginField> mPluginAttributes;
    std::string mNamespace;
};

#endif
