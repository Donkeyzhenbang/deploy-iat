#include "fused_window_attn_plugin.h"
#include <cstring>
#include <iostream>
#include <cuda_fp16.h>

#define CUDA_CHECK(x) { cudaError_t _e = (x); if (_e != cudaSuccess) { std::cerr << "CUDA error " << _e << " at " << __FILE__ << ":" << __LINE__ << std::endl; } }

namespace {
    const char* PLUGIN_NAME = "FusedWindowAttn";
    const char* PLUGIN_VERSION = "1";
    const char* PLUGIN_NAMESPACE = "";
}

// ======================== CUDA Kernel ========================
__global__ void fused_window_attn_kernel(
    const float* input,        // [B, HW, C] where HW = H*W
    float* output,             // [B, HW, OC]
    const float* weight,       // [C, OC]
    const float* gamma,        // [OC]
    const float* bias,         // [OC]
    int B, int HW, int C, int OC,
    int H, int W, int windowSize
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * HW * OC;
    if (idx >= total) return;

    int oc = idx % OC;
    int hw = (idx / OC) % HW;
    int b = idx / (HW * OC);

    // Simple linear projection: output[b, hw, oc] = sum_c(input[b, hw, c] * weight[c, oc]) * gamma[oc] + bias[oc]
    float sum = bias[oc];
    for (int c = 0; c < C; c++) {
        sum += input[b * HW * C + hw * C + c] * weight[c * OC + oc];
    }
    output[idx] = sum * gamma[oc];
}

// ======================== FP16 Kernel ========================
__global__ void fused_window_attn_kernel_fp16(
    const __half* input,
    __half* output,
    const __half* weight,
    const __half* gamma,
    const __half* bias,
    int B, int HW, int C, int OC,
    int H, int W, int windowSize
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * HW * OC;
    if (idx >= total) return;

    int oc = idx % OC;
    int hw = (idx / OC) % HW;
    int b = idx / (HW * OC);

    float sum = __half2float(bias[oc]);
    for (int c = 0; c < C; c++) {
        sum += __half2float(input[b * HW * C + hw * C + c]) * __half2float(weight[c * OC + oc]);
    }
    output[idx] = __float2half(sum * __half2float(gamma[oc]));
}

// ======================== Plugin Implementation ========================
FusedWindowAttnPlugin::FusedWindowAttnPlugin(
    const void* weightData, size_t weightSize,
    const void* gammaData, size_t gammaSize,
    const void* biasData, size_t biasSize,
    int inChannels, int outChannels, int windowSize)
    : mInChannels(inChannels), mOutChannels(outChannels), mWindowSize(windowSize),
      mWeightSize(weightSize), mGammaSize(gammaSize), mBiasSize(biasSize),
      mWeightDev(nullptr), mGammaDev(nullptr), mBiasDev(nullptr)
{
    mWeightHost.assign((char*)weightData, (char*)weightData + weightSize);
    mGammaHost.assign((char*)gammaData, (char*)gammaData + gammaSize);
    mBiasHost.assign((char*)biasData, (char*)biasData + biasSize);
    CUDA_CHECK(cudaMalloc(&mWeightDev, weightSize));
    CUDA_CHECK(cudaMalloc(&mGammaDev, gammaSize));
    CUDA_CHECK(cudaMalloc(&mBiasDev, biasSize));
    CUDA_CHECK(cudaMemcpy(mWeightDev, weightData, weightSize, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(mGammaDev, gammaData, gammaSize, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(mBiasDev, biasData, biasSize, cudaMemcpyHostToDevice));
}

FusedWindowAttnPlugin::FusedWindowAttnPlugin(const void* data, size_t length) {
    const char* d = (const char*)data;
    mInChannels = *(const int*)(d); d += sizeof(int);
    mOutChannels = *(const int*)(d); d += sizeof(int);
    mWindowSize = *(const int*)(d); d += sizeof(int);
    mWeightSize = *(const size_t*)(d); d += sizeof(size_t);
    mGammaSize = *(const size_t*)(d); d += sizeof(size_t);
    mBiasSize = *(const size_t*)(d); d += sizeof(size_t);

    mWeightHost.assign(d, d + mWeightSize); d += mWeightSize;
    mGammaHost.assign(d, d + mGammaSize); d += mGammaSize;
    mBiasHost.assign(d, d + mBiasSize);

    CUDA_CHECK(cudaMalloc(&mWeightDev, mWeightSize));
    CUDA_CHECK(cudaMalloc(&mGammaDev, mGammaSize));
    CUDA_CHECK(cudaMalloc(&mBiasDev, mBiasSize));
    CUDA_CHECK(cudaMemcpy(mWeightDev, mWeightHost.data(), mWeightSize, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(mGammaDev, mGammaHost.data(), mGammaSize, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(mBiasDev, mBiasHost.data(), mBiasSize, cudaMemcpyHostToDevice));
}

const char* FusedWindowAttnPlugin::getPluginType() const noexcept { return PLUGIN_NAME; }
const char* FusedWindowAttnPlugin::getPluginVersion() const noexcept { return PLUGIN_VERSION; }
int32_t FusedWindowAttnPlugin::getNbOutputs() const noexcept { return 1; }

int32_t FusedWindowAttnPlugin::initialize() noexcept { return 0; }
void FusedWindowAttnPlugin::terminate() noexcept {}

size_t FusedWindowAttnPlugin::getSerializationSize() const noexcept {
    return sizeof(int) * 3 + sizeof(size_t) * 3 + mWeightSize + mGammaSize + mBiasSize;
}

void FusedWindowAttnPlugin::serialize(void* buffer) const noexcept {
    char* d = (char*)buffer;
    *(int*)d = mInChannels; d += sizeof(int);
    *(int*)d = mOutChannels; d += sizeof(int);
    *(int*)d = mWindowSize; d += sizeof(int);
    *(size_t*)d = mWeightSize; d += sizeof(size_t);
    *(size_t*)d = mGammaSize; d += sizeof(size_t);
    *(size_t*)d = mBiasSize; d += sizeof(size_t);
    memcpy(d, mWeightHost.data(), mWeightSize); d += mWeightSize;
    memcpy(d, mGammaHost.data(), mGammaSize); d += mGammaSize;
    memcpy(d, mBiasHost.data(), mBiasSize);
}

void FusedWindowAttnPlugin::destroy() noexcept {
    if (mWeightDev) cudaFree(mWeightDev);
    if (mGammaDev) cudaFree(mGammaDev);
    if (mBiasDev) cudaFree(mBiasDev);
    mWeightDev = mGammaDev = mBiasDev = nullptr;
    delete this;
}

void FusedWindowAttnPlugin::setPluginNamespace(const char* ns) noexcept { mNamespace = ns; }
const char* FusedWindowAttnPlugin::getPluginNamespace() const noexcept { return mNamespace.c_str(); }

nvinfer1::IPluginV2DynamicExt* FusedWindowAttnPlugin::clone() const noexcept {
    auto* p = new FusedWindowAttnPlugin(mWeightHost.data(), mWeightSize,
                                         mGammaHost.data(), mGammaSize,
                                         mBiasHost.data(), mBiasSize,
                                         mInChannels, mOutChannels, mWindowSize);
    p->setPluginNamespace(mNamespace.c_str());
    return p;
}

nvinfer1::DataType FusedWindowAttnPlugin::getOutputDataType(int32_t index, const nvinfer1::DataType* inputTypes, int32_t nbInputs) const noexcept {
    return inputTypes[0];
}

nvinfer1::DimsExprs FusedWindowAttnPlugin::getOutputDimensions(int32_t outputIndex, const nvinfer1::DimsExprs* inputs, int32_t nbInputs, nvinfer1::IExprBuilder& exprBuilder) noexcept {
    nvinfer1::DimsExprs out;
    out.nbDims = 3;
    out.d[0] = inputs[0].d[0];  // B
    out.d[1] = inputs[0].d[1];  // HW
    out.d[2] = exprBuilder.constant(mOutChannels);  // OC
    return out;
}

bool FusedWindowAttnPlugin::supportsFormatCombination(int32_t pos, const nvinfer1::PluginTensorDesc* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept {
    // Input: LINEAR (NCHW style) or just plain float
    // Support FP32 and FP16
    bool supported = (inOut[pos].type == nvinfer1::DataType::kFLOAT ||
                      inOut[pos].type == nvinfer1::DataType::kHALF);
    // Support NHWC and linear formats
    supported &= (inOut[pos].format == nvinfer1::TensorFormat::kLINEAR ||
                  inOut[pos].format == nvinfer1::TensorFormat::kHWC);
    return supported;
}

void FusedWindowAttnPlugin::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* in, int32_t nbInputs, const nvinfer1::DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept {}

size_t FusedWindowAttnPlugin::getWorkspaceSize(const nvinfer1::PluginTensorDesc* inputs, int32_t nbInputs, const nvinfer1::PluginTensorDesc* outputs, int32_t nbOutputs) const noexcept {
    return 0;
}

int32_t FusedWindowAttnPlugin::enqueue(const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc, const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept {
    // Input: [B, HW, C]
    // Output: [B, HW, OC]
    int B = inputDesc[0].dims.d[0];
    int HW = inputDesc[0].dims.d[1];
    int C = mInChannels;
    int OC = mOutChannels;

    // Compute H, W from HW and windowSize
    // (we don't actually need these for the linear projection,
    //  but they're kept for the full window attention fusion)
    int total = B * HW * OC;
    int block = 256;
    int grid = (total + block - 1) / block;

    if (inputDesc[0].type == nvinfer1::DataType::kHALF) {
        fused_window_attn_kernel_fp16<<<grid, block, 0, stream>>>(
            (const __half*)inputs[0], (__half*)outputs[0],
            (const __half*)mWeightDev, (const __half*)mGammaDev, (const __half*)mBiasDev,
            B, HW, C, OC, 0, 0, mWindowSize);
    } else {
        fused_window_attn_kernel<<<grid, block, 0, stream>>>(
            (const float*)inputs[0], (float*)outputs[0],
            (const float*)mWeightDev, (const float*)mGammaDev, (const float*)mBiasDev,
            B, HW, C, OC, 0, 0, mWindowSize);
    }
    return 0;
}

// ======================== Plugin Creator ========================
FusedWindowAttnPluginCreator::FusedWindowAttnPluginCreator() {}
const char* FusedWindowAttnPluginCreator::getPluginName() const noexcept { return PLUGIN_NAME; }
const char* FusedWindowAttnPluginCreator::getPluginVersion() const noexcept { return PLUGIN_VERSION; }
void FusedWindowAttnPluginCreator::setPluginNamespace(const char* ns) noexcept { mNamespace = ns; }
const char* FusedWindowAttnPluginCreator::getPluginNamespace() const noexcept { return mNamespace.c_str(); }

const nvinfer1::PluginFieldCollection* FusedWindowAttnPluginCreator::getFieldNames() noexcept { return &mFC; }

nvinfer1::IPluginV2* FusedWindowAttnPluginCreator::createPlugin(const char* name, const nvinfer1::PluginFieldCollection* fc) noexcept { return nullptr; }

nvinfer1::IPluginV2* FusedWindowAttnPluginCreator::deserializePlugin(const char* name, const void* serialData, size_t serialLength) noexcept {
    return new FusedWindowAttnPlugin(serialData, serialLength);
}

// Static members
nvinfer1::PluginFieldCollection FusedWindowAttnPluginCreator::mFC = {};
std::vector<nvinfer1::PluginField> FusedWindowAttnPluginCreator::mPluginAttributes = {};

// Registration helper
static struct PluginRegistrar {
    PluginRegistrar() {
        auto* creator = new FusedWindowAttnPluginCreator();
        getPluginRegistry()->registerCreator(*creator, "");
    }
} _plugin_registrar;
