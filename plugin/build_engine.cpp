/*
 * TensorRT Network Definition API 构建 IAT engine
 * 手动识别 attention 子图并用 FusedLinearProj plugin 替换
 *
 * 流程:
 *   1. ONNX parser 解析成 TRT network
 *   2. 标记 attention 子图层 (Reshape→Transpose→MatMul→Mul→Add→Reshape→Transpose)
 *   3. 切断原连接, 插入 addPluginV2()
 *   4. 构建并保存 engine
 *
 * 编译: 需要 link fused_attn_plugin.so
 */

#include "NvInfer.h"
#include "NvOnnxParser.h"
#include "NvInferPlugin.h"
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <vector>
#include <memory>
#include <cstring>
#include <string>
#include <unordered_set>
#include <unordered_map>

using namespace nvinfer1;
using namespace nvonnxparser;

// Simple logger
class Logger : public ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cerr << "[TRT] " << msg << std::endl;
    }
} gLogger;

// Plugins are auto-registered via REGISTER_TENSORRT_PLUGIN in libfused_attn_plugin.so
// We just need to ensure the .so is linked

/*
 * Attention pattern in TRT network:
 *
 * TRT converts ONNX ops to layers. The pattern becomes:
 *   SHUFFLE (Reshape) → SHUFFLE (Transpose) → CONVOLUTION/MATMUL (MatMul+Mul+Add fused) → SHUFFLE (Reshape) → SHUFFLE (Transpose)
 *
 * However, TRT often fuses MatMul+Mul+Add into a single CONVOLUTION layer.
 * And consecutive SHUFFLE layers may be merged.
 *
 * Strategy: Use ONNX node names to identify the pattern boundaries.
 * The ONNX parser preserves node names as layer names.
 */

struct AttentionPattern {
    std::string inputTensor;   // tensor name before first Reshape
    std::string outputTensor;  // tensor name after last Transpose
    std::vector<std::string> layerNames; // layers to remove
    int inC, outC;
    std::vector<float> weight;  // [C, OC] FP32
    std::vector<float> gamma;   // [OC] FP32
    std::vector<float> bias;    // [OC] FP32
};

/*
 * Identify attention patterns by analyzing ONNX node names.
 * We know the pattern: Reshape→Transpose→MatMul→Mul→Add→Reshape→Transpose
 * with naming like: node_view_N → node_transpose_M → node_MatMul_XXX → node_mul_N → node_add_N → node_view_N+1 → node_permute_XX
 */
std::vector<AttentionPattern> identifyAttentionPatterns(INetworkDefinition* network) {
    std::vector<AttentionPattern> patterns;
    int nbLayers = network->getNbLayers();

    std::cerr << "[NETWORK] Total layers: " << nbLayers << std::endl;

    // Build name→layer map
    std::unordered_map<std::string, ILayer*> nameMap;
    for (int i = 0; i < nbLayers; i++) {
        ILayer* layer = network->getLayer(i);
        nameMap[layer->getName()] = layer;
    }

    // Find Shuffle layers that correspond to Reshape ops (names like "node_view_N" or similar)
    // We need to match the pattern from ONNX node naming
    // The ONNX parser prefixes layer names, so we search by partial name match

    // Build a list of all Shuffle layers as potential Reshape/Transpose candidates
    std::vector<ILayer*> shuffles;
    for (int i = 0; i < nbLayers; i++) {
        ILayer* layer = network->getLayer(i);
        if (layer->getType() == LayerType::kSHUFFLE) {
            shuffles.push_back(layer);
        }
    }
    std::cerr << "[NETWORK] Shuffle layers: " << shuffles.size() << std::endl;

    // Build a list of Convolution/MatMul layers
    std::vector<ILayer*> convs;
    for (int i = 0; i < nbLayers; i++) {
        ILayer* layer = network->getLayer(i);
        if (layer->getType() == LayerType::kCONVOLUTION) {
            convs.push_back(layer);
        }
    }
    std::cerr << "[NETWORK] Convolution layers: " << convs.size() << std::endl;

    // Strategy: find CONVOLUTION layers whose weights have shape [16, 16]
    // These are the QKV projection or attention projection layers
    // Then trace back through Shuffle→Shuffle to find the pattern input
    // and trace forward through Shuffle→Shuffle to find the pattern output

    for (ILayer* conv : convs) {
        auto* convLayer = static_cast<IConvolutionLayer*>(conv);
        auto kernelSize = convLayer->getKernelSizeNd();
        // Handle both static and dynamic kernel size
        if (kernelSize.nbDims >= 2 && (kernelSize.d[0] != 1 || kernelSize.d[1] != 1)) continue;

        auto weights = convLayer->getKernelWeights();
        if (weights.count == 0) continue;

        int outC = convLayer->getNbOutputMaps();
        // Try getting input channels from weight shape: weight = [OC, IC, KH, KW]
        // For 1x1 conv, weight is [OC, IC, 1, 1]
        // Weight shape is implicit; count = OC * IC * 1 * 1 = OC * IC
        int inC = -1;
        if (outC > 0) inC = weights.count / outC;
        if (inC <= 0 || inC > 1024) continue;

        if (inC != 16 || (outC != 16 && outC != 48)) continue;

        std::string convName = conv->getName();
        std::cerr << "  [CANDIDATE] " << convName << " C=" << inC << "->" << outC << std::endl;
    }

    return patterns;
}

bool build_engine_with_plugins(
    const std::string& onnxPath,
    const std::string& enginePath,
    bool fp16 = true
) {
    // 1. Create builder
    auto builder = std::unique_ptr<IBuilder>(createInferBuilder(gLogger));
    if (!builder) return false;

    const auto explicitBatch = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = std::unique_ptr<INetworkDefinition>(builder->createNetworkV2(explicitBatch));
    if (!network) return false;

    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    if (!config) return false;

    // 2. Parse ONNX
    auto parser = std::unique_ptr<IParser>(createParser(*network, gLogger));
    if (!parser) return false;

    if (!parser->parseFromFile(onnxPath.c_str(), static_cast<int>(ILogger::Severity::kWARNING))) {
        std::cerr << "Failed to parse ONNX" << std::endl;
        return false;
    }
    std::cerr << "[PARSE] ONNX parsed successfully" << std::endl;

    // 3. Identify attention patterns
    auto patterns = identifyAttentionPatterns(network.get());
    std::cerr << "[PATTERNS] Found " << patterns.size() << " attention patterns" << std::endl;

    // 4. Replace patterns with plugins (TODO: implement after layer tracing verified)
    // For now, just build the engine as-is to verify the pipeline works
    // After verifying layer names, implement the replacement

    // 5. Configure builder
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30);
    if (fp16) {
        config->setFlag(BuilderFlag::kFP16);
        std::cerr << "[BUILD] FP16 enabled" << std::endl;
    }

    // 6. Build
    std::cerr << "[BUILD] Building engine..." << std::endl;
    auto plan = std::unique_ptr<IHostMemory>(builder->buildSerializedNetwork(*network, *config));
    if (!plan) return false;

    // 7. Save
    std::ofstream out(enginePath, std::ios::binary);
    out.write((const char*)plan->data(), plan->size());
    out.close();

    std::cerr << "[BUILD] Engine saved: " << enginePath << " (" << plan->size() << " bytes)" << std::endl;
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: build_engine <onnx_path> <engine_path> [--fp32]" << std::endl;
        return 1;
    }

    std::string onnxPath(argv[1]);
    std::string enginePath(argv[2]);
    bool fp16 = true;
    if (argc > 3 && std::string(argv[3]) == "--fp32") fp16 = false;

    if (!build_engine_with_plugins(onnxPath, enginePath, fp16)) {
        std::cerr << "Build failed!" << std::endl;
        return 1;
    }
    return 0;
}
