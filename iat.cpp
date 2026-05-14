#include "argsParser.h"
#include "buffers.h"
#include "common.h"
#include "logger.h"
#include "parserOnnxConfig.h"

#include "opencv2/opencv.hpp"

#include "NvInfer.h"
#include "NvInferPlugin.h"
#include <cuda_runtime_api.h>
#include <cstdlib>
#include <cstdint>
#include <vector>

using namespace nvinfer1;
using samplesCommon::SampleUniquePtr;

#define CUDA_CHECK(callstr)\
    {\
        cudaError_t error_code = callstr;\
        if (error_code != cudaSuccess) {\
            std::cerr << "CUDA error " << error_code << " at " << __FILE__ << ":" << __LINE__;\
            assert(0);\
        }\
    }

class CustomLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept {}

    void log(Severity severity, const char* msg, va_list args) noexcept {}
};

class MyIAT
{
public:
    MyIAT(const samplesCommon::OnnxSampleParams& params, const std::string& engine_name)
        : mParams(params)
        , mEngine(nullptr)
        , engine_save_name(engine_name)
    {
    }

    bool build();
    bool infer();

    CustomLogger gLogger;

private:
    samplesCommon::OnnxSampleParams mParams;
    nvinfer1::Dims mInputDims;
    nvinfer1::Dims mOutputDims;
    std::string engine_save_name;
    std::shared_ptr<nvinfer1::ICudaEngine> mEngine;
};

bool MyIAT::build() {
    auto builder = SampleUniquePtr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(sample::gLogger.getTRTLogger()));
    if (!builder) {
        return false;
    }

    const auto explicitBatch = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = SampleUniquePtr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(explicitBatch));
    if (!network) {
        return false;
    }

    auto config = SampleUniquePtr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
    if (!config) {
        return false;
    }

    auto parser = SampleUniquePtr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, sample::gLogger.getTRTLogger()));
    if (!parser) {
        return false;
    }

    std::string model_path = mParams.onnxFileName;
    std::cerr << "model_path: " << model_path << std::endl;
    auto parsed = parser->parseFromFile(model_path.c_str(), static_cast<int>(sample::gLogger.getReportableSeverity()));
    if (!parsed) {
        return false;
    }
    std::cerr << "onnx parse success" << std::endl;

    std::cerr << "Number of inputs: " << network->getNbInputs() << std::endl;
    std::cerr << "Number of outputs: " << network->getNbOutputs() << std::endl;

    for (int i = 0; i < network->getNbInputs(); i++) {
        auto input = network->getInput(i);
        std::cerr << "Input " << i << ": " << input->getName() << " - " << input->getDimensions() << std::endl;
    }
    for (int i = 0; i < network->getNbOutputs(); i++) {
        auto output = network->getOutput(i);
        std::cerr << "Output " << i << ": " << output->getName() << " - " << output->getDimensions() << std::endl;
    }

    mInputDims = network->getInput(0)->getDimensions();
    mOutputDims = network->getOutput(0)->getDimensions();

    auto profileStream = samplesCommon::makeCudaStream();
    if (!profileStream) {
        return false;
    }
    config->setProfileStream(*profileStream);

    // 限制 workspace 大小避免内存不足
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30);  // 1GB

    // 启用 FP16 减少内存压力
    config->setFlag(BuilderFlag::kFP16);
    std::cerr << "FP16 mode enabled" << std::endl;

    // 添加 dynamic optimization profile (降 MAX 到 1024 减少内存压力)
    IOptimizationProfile* profile = builder->createOptimizationProfile();
    profile->setDimensions("input", OptProfileSelector::kMIN, Dims4{1, 3, 64, 64});
    profile->setDimensions("input", OptProfileSelector::kOPT, Dims4{1, 3, 512, 512});
    profile->setDimensions("input", OptProfileSelector::kMAX, Dims4{1, 3, 1536, 1536});
    config->addOptimizationProfile(profile);
    std::cerr << "Added optimization profile: MIN=64x64, OPT=512x512, MAX=1024x1024" << std::endl;

    std::cerr << "Start generating and saving the engine..." << std::endl;
    SampleUniquePtr<IHostMemory> plan{builder->buildSerializedNetwork(*network, *config)};
    if (!plan) {
        return false;
    }
    std::cerr << "plan_size: " << plan->size() << std::endl;

    std::ofstream p(engine_save_name, std::ios::binary);
    if (!p) {
        std::cerr << "Could not open plan output file" << std::endl;
        assert(false);
    }
    p.write(reinterpret_cast<const char*>(plan->data()), plan->size());
    p.close();
    // 不要手动 destroy，SampleUniquePtr 析构时会自动处理

    return true;
}

bool MyIAT::infer() {
    std::ifstream file(engine_save_name, std::ios::binary);
    if (!file.good()) {
        std::cerr << "read " << engine_save_name << " error!" << std::endl;
        assert(false);
    }
    unsigned int size = 0;
    file.seekg(0, file.end);
    size = file.tellg();
    file.seekg(0, file.beg);
    char* serialized_engine = new char[size];
    assert(serialized_engine);
    file.read(serialized_engine, size);
    file.close();

    SampleUniquePtr<IRuntime> runtime{createInferRuntime(gLogger)};
    if (!runtime) {
        return false;
    }

    bool didInitPlugins = initLibNvInferPlugins(nullptr, "");

    mEngine = std::shared_ptr<nvinfer1::ICudaEngine>(runtime->deserializeCudaEngine(serialized_engine, size), samplesCommon::InferDeleter());
    if (!mEngine) {
        return false;
    }

    auto context = SampleUniquePtr<nvinfer1::IExecutionContext>(mEngine->createExecutionContext());
    if (!context) {
        return false;
    }

    // 先读取输入图片获取实际尺寸
    std::string img_path = mParams.dataDirs.empty() ? "../test.png" : mParams.dataDirs[0];
    cv::Mat img_input = cv::imread(img_path, cv::IMREAD_UNCHANGED);
    if (img_input.empty()) {
        std::cerr << "Failed to read image" << std::endl;
        return false;
    }
    std::cerr << "input type: " << img_input.type() << " row: " << img_input.rows << " col: " << img_input.cols << " channel: " << img_input.channels() << std::endl;

    int origH = img_input.rows;
    int origW = img_input.cols;
    int inputH = origH;
    int inputW = origW;

    // 如果输入尺寸超过 MAX(1536)，等比缩放到 MAX 以内
    const int MAX_DIM = 1536;
    bool didResize = false;
    if (inputW > MAX_DIM || inputH > MAX_DIM) {
        double scale = (double)MAX_DIM / std::max(inputW, inputH);
        int newW = (int)(inputW * scale);
        int newH = (int)(inputH * scale);
        std::cerr << "Input " << inputW << "x" << inputH << " exceeds MAX=" << MAX_DIM
                  << ", resizing to " << newW << "x" << newH << std::endl;
        cv::resize(img_input, img_input, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
        inputW = newW;
        inputH = newH;
        didResize = true;
    }

    // 设置动态输入维度
    nvinfer1::Dims4 inputDims{1, 3, inputH, inputW};
    if (!context->setBindingDimensions(0, inputDims)) {
        std::cerr << "ERROR: setBindingDimensions(" << inputH << "x" << inputW << ") failed!" << std::endl;
        std::cerr << "Engine profile dimensions for input (binding 0):" << std::endl;
        std::cerr << "  MIN: " << mEngine->getProfileDimensions(0, 0, OptProfileSelector::kMIN) << std::endl;
        std::cerr << "  OPT: " << mEngine->getProfileDimensions(0, 0, OptProfileSelector::kOPT) << std::endl;
        std::cerr << "  MAX: " << mEngine->getProfileDimensions(0, 0, OptProfileSelector::kMAX) << std::endl;
        return false;
    }
    std::cerr << "Set input binding dims to: [1, 3, " << inputH << ", " << inputW << "]" << std::endl;

    // 从 context 查询所有 binding 的实际维度（输出会自动推导）
    int nbBindings = mEngine->getNbBindings();
    std::vector<int64_t> bindingSizes(nbBindings, 0);
    for (int b = 0; b < nbBindings; b++) {
        nvinfer1::Dims dims = context->getBindingDimensions(b);
        bindingSizes[b] = samplesCommon::volume(dims);
        std::cerr << "Binding " << b << " (" << mEngine->getBindingName(b) << "): ["
                  << dims.d[0] << ", " << dims.d[1] << ", " << dims.d[2] << ", " << dims.d[3]
                  << "] size=" << bindingSizes[b] << std::endl;
    }

    // 按实际尺寸分配 buffers
    std::vector<void*> buffers(nbBindings, nullptr);
    for (int b = 0; b < nbBindings; b++) {
        CUDA_CHECK(cudaMalloc(&buffers[b], bindingSizes[b] * sizeof(float)));
    }

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    float* data = new float[3 * inputH * inputW];
    float* output = new float[3 * inputH * inputW];

    int i = 0;
    if (img_input.type() == CV_8UC3) {
        for (int row = 0; row < inputH; row++) {
            uchar* uc_pixel = img_input.data + row * img_input.step;
            for (int col = 0; col < inputW; col++) {
                data[i] = (float)(uc_pixel[2]) / 255.0;
                data[i + inputH * inputW] = (float)(uc_pixel[1]) / 255.0;
                data[i + 2 * inputH * inputW] = (float)(uc_pixel[0]) / 255.0;
                uc_pixel += 3;
                ++i;
            }
        }
    } else if (img_input.type() == CV_16UC3) {
        for (int row = 0; row < inputH; row++) {
            uint16_t* us_pixel = (uint16_t*)(img_input.data + row * img_input.step);
            for (int col = 0; col < inputW; col++) {
                data[i] = (float)(us_pixel[2]) / 65535.0;
                data[i + inputH * inputW] = (float)(us_pixel[1]) / 65535.0;
                data[i + 2 * inputH * inputW] = (float)(us_pixel[0]) / 65535.0;
                us_pixel += 3;
                ++i;
            }
        }
    } else {
        std::cerr << "Unsupported image type: " << img_input.type() << std::endl;
        return false;
    }

    // 按名字找到 output_enhanced 的 binding index
    int outputIdx = mEngine->getBindingIndex("output_enhanced");
    if (outputIdx < 0) {
        std::cerr << "Cannot find binding 'output_enhanced'" << std::endl;
        return false;
    }
    std::cerr << "output_enhanced binding index: " << outputIdx << std::endl;

    CUDA_CHECK(cudaMemcpyAsync(buffers[0], data, 3 * inputH * inputW * sizeof(float), cudaMemcpyHostToDevice, stream));
    context->enqueue(1, buffers.data(), stream, nullptr);
    CUDA_CHECK(cudaMemcpyAsync(output, buffers[outputIdx], 3 * inputH * inputW * sizeof(float), cudaMemcpyDeviceToHost, stream));
    cudaStreamSynchronize(stream);

    i = 0;
    cv::Mat img_output = cv::Mat(inputH, inputW, CV_8UC3);
    for (int row = 0; row < inputH; row++) {
        uchar* uc_pixel = img_output.data + row * img_output.step;
        for (int col = 0; col < inputW; col++) {
            uc_pixel[2] = (uchar)(std::min(1.0f, std::max(0.0f, output[i])) * 255.0);
            uc_pixel[1] = (uchar)(std::min(1.0f, std::max(0.0f, output[i + inputH * inputW])) * 255.0);
            uc_pixel[0] = (uchar)(std::min(1.0f, std::max(0.0f, output[i + 2 * inputH * inputW])) * 255.0);
            uc_pixel += 3;
            ++i;
        }
    }

    if (didResize) {
        cv::resize(img_output, img_output, cv::Size(origW, origH), 0, 0, cv::INTER_LINEAR);
        std::cerr << "Resized output back to original: " << origW << "x" << origH << std::endl;
    }

    bool success = cv::imwrite("output.png", img_output);
    if (!success) {
        std::cout << "Unable to save the image" << std::endl;
        return false;
    }
    std::cerr << "Saved output to output.png (" << img_output.cols << "x" << img_output.rows << ")" << std::endl;

    cudaStreamDestroy(stream);
    for (int b = 0; b < nbBindings; b++) {
        CUDA_CHECK(cudaFree(buffers[b]));
    }
    delete[] serialized_engine;
    delete[] data;
    delete[] output;
    return true;
}

int main(int argc, char** argv)
{
    std::string onnx_name = "";
    std::string engine_name = "";
    std::string img_dir = "";
    samplesCommon::OnnxSampleParams params;

    if (argc != 4) {
        std::cerr << "arguments not right!" << std::endl;
        std::cerr << "./IAT -s [engine] [onnx] // serialize model to plan file" << std::endl;
        std::cerr << "./IAT -d [engine] [img] // deserialize plan file and run inference" << std::endl;
        return -1;
    }

    if (std::string(argv[1]) == "-s") {
        engine_name = std::string(argv[2]);
        onnx_name = std::string(argv[3]);
        params.onnxFileName = onnx_name;
        params.inputTensorNames.push_back("input");
        params.outputTensorNames.push_back("output_enhanced");
        params.dataDirs.push_back(img_dir);
    }
    else if (std::string(argv[1]) == "-d") {
        engine_name = std::string(argv[2]);
        img_dir = std::string(argv[3]);
        params.onnxFileName = onnx_name;
        params.inputTensorNames.push_back("input");
        params.outputTensorNames.push_back("output_enhanced");
        params.dataDirs.push_back(img_dir);
    }
    else {
        std::cerr << "arguments not right!" << std::endl;
        return -1;
    }

    MyIAT iat(params, engine_name);

    if (std::string(argv[1]) == "-s") {
        if (!iat.build()) {
            return -1;
        }
        return 0;
    }

    if (std::string(argv[1]) == "-d") {
        if (!iat.infer()) {
            return -1;
        }
    }

    return 0;
}
