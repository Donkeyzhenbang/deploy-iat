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
#include <chrono>
#include <vector>
#include <string>

using namespace nvinfer1;
using samplesCommon::SampleUniquePtr;
namespace ch = std::chrono;

#define CUDA_CHECK(callstr) \
    { cudaError_t error_code = callstr; \
      if (error_code != cudaSuccess) { \
          std::cerr << "CUDA error " << error_code << " at " << __FILE__ << ":" << __LINE__; \
          assert(0); } }

class CustomLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept {}
    void log(Severity severity, const char* msg, va_list args) noexcept {}
};

class MyIAT {
public:
    MyIAT(const samplesCommon::OnnxSampleParams& params, const std::string& engine_name)
        : mParams(params), engine_save_name(engine_name),
          mEngine(nullptr), mContext(nullptr), mStream(nullptr),
          mGraph(nullptr), mGraphExec(nullptr), mGraphCaptured(false),
          mCapturedH(0), mCapturedW(0),
          mPinnedInput(nullptr), mPinnedOutput(nullptr),
          mMaxInputBytes(0), mMaxOutputBytes(0)
    {}

    bool build();
    bool init();
    bool infer(const std::string& img_path);
    void cleanup();

    CustomLogger gLogger;

private:
    samplesCommon::OnnxSampleParams mParams;
    nvinfer1::Dims mInputDims, mOutputDims;
    std::string engine_save_name;

    // Persistent TRT
    std::shared_ptr<nvinfer1::ICudaEngine> mEngine;
    std::shared_ptr<nvinfer1::IExecutionContext> mContext;

    // Persistent CUDA
    cudaStream_t mStream;
    std::vector<void*> mBuffers;
    std::vector<int64_t> mBufferSizes;
    int mNbBindings, mOutputIdx;

    // Pinned memory (allocated once for MAX=1536)
    float* mPinnedInput;
    float* mPinnedOutput;
    size_t mMaxInputBytes, mMaxOutputBytes;

    // CUDA Graph
    cudaGraph_t mGraph;
    cudaGraphExec_t mGraphExec;
    bool mGraphCaptured;
    int mCapturedH, mCapturedW;

    // Engine profile info
    bool mEngineIsFixed;
    int mFixedH, mFixedW;
    int mMaxDim;
};

// ======================== BUILD ========================
bool MyIAT::build() {
    auto builder = SampleUniquePtr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(sample::gLogger.getTRTLogger()));
    if (!builder) return false;

    const auto explicitBatch = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = SampleUniquePtr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(explicitBatch));
    if (!network) return false;

    auto config = SampleUniquePtr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
    if (!config) return false;

    auto parser = SampleUniquePtr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, sample::gLogger.getTRTLogger()));
    if (!parser) return false;

    std::string model_path = mParams.onnxFileName;
    std::cerr << "model_path: " << model_path << std::endl;
    if (!parser->parseFromFile(model_path.c_str(), static_cast<int>(sample::gLogger.getReportableSeverity())))
        return false;
    std::cerr << "onnx parse success" << std::endl;

    mInputDims = network->getInput(0)->getDimensions();
    mOutputDims = network->getOutput(0)->getDimensions();

    auto profileStream = samplesCommon::makeCudaStream();
    if (!profileStream) return false;
    config->setProfileStream(*profileStream);

    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30);
    config->setFlag(BuilderFlag::kFP16);
    std::cerr << "FP16 mode enabled" << std::endl;

    IOptimizationProfile* profile = builder->createOptimizationProfile();
    profile->setDimensions("input", OptProfileSelector::kMIN, Dims4{1, 3, 64, 64});
    profile->setDimensions("input", OptProfileSelector::kOPT, Dims4{1, 3, 512, 512});
    profile->setDimensions("input", OptProfileSelector::kMAX, Dims4{1, 3, 1536, 1536});
    config->addOptimizationProfile(profile);
    std::cerr << "Added optimization profile: MIN=64x64, OPT=512x512, MAX=1536x1536" << std::endl;

    std::cerr << "Start generating and saving the engine..." << std::endl;
    SampleUniquePtr<IHostMemory> plan{builder->buildSerializedNetwork(*network, *config)};
    if (!plan) return false;
    std::cerr << "plan_size: " << plan->size() << std::endl;

    std::ofstream p(engine_save_name, std::ios::binary);
    if (!p) { std::cerr << "Could not open plan output file" << std::endl; return false; }
    p.write(reinterpret_cast<const char*>(plan->data()), plan->size());
    p.close();
    return true;
}

// ======================== INIT (once, persistent) ========================
bool MyIAT::init() {
    std::ifstream file(engine_save_name, std::ios::binary);
    if (!file.good()) { std::cerr << "read " << engine_save_name << " error!" << std::endl; return false; }
    file.seekg(0, file.end);
    unsigned int size = file.tellg();
    file.seekg(0, file.beg);
    char* serialized_engine = new char[size];
    file.read(serialized_engine, size);
    file.close();

    SampleUniquePtr<IRuntime> runtime{createInferRuntime(gLogger)};
    if (!runtime) { delete[] serialized_engine; return false; }
    initLibNvInferPlugins(nullptr, "");

    mEngine = std::shared_ptr<nvinfer1::ICudaEngine>(
        runtime->deserializeCudaEngine(serialized_engine, size), samplesCommon::InferDeleter());
    delete[] serialized_engine;
    if (!mEngine) return false;

    mContext = std::shared_ptr<nvinfer1::IExecutionContext>(
        mEngine->createExecutionContext(), samplesCommon::InferDeleter());
    if (!mContext) return false;

    // L2 cache persist (Jetson Orin)
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    if (prop.persistingL2CacheMaxSize > 0)
        mContext->setPersistentCacheLimit(prop.persistingL2CacheMaxSize);

    // Persistent stream
    CUDA_CHECK(cudaStreamCreate(&mStream));

    // Allocate device buffers at MAX=1536
    nvinfer1::Dims4 maxDims{1, 3, 1536, 1536};
    mContext->setBindingDimensions(0, maxDims);
    mNbBindings = mEngine->getNbBindings();
    mBuffers.resize(mNbBindings, nullptr);
    mBufferSizes.resize(mNbBindings, 0);
    for (int b = 0; b < mNbBindings; b++) {
        nvinfer1::Dims dims = mContext->getBindingDimensions(b);
        mBufferSizes[b] = samplesCommon::volume(dims);
        CUDA_CHECK(cudaMalloc(&mBuffers[b], mBufferSizes[b] * sizeof(float)));
    }

    mOutputIdx = mEngine->getBindingIndex("output_enhanced");
    if (mOutputIdx < 0) { std::cerr << "Cannot find output_enhanced" << std::endl; return false; }

    // Pinned memory at MAX size
    mMaxOutputBytes = 3 * 1536 * 1536;  // float count
    CUDA_CHECK(cudaMallocHost(&mPinnedInput, mMaxOutputBytes * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&mPinnedOutput, mMaxOutputBytes * sizeof(float)));

    // Detect engine profile: fixed or dynamic
    {
        nvinfer1::Dims minDims = mEngine->getProfileDimensions(0, 0, OptProfileSelector::kMIN);
        nvinfer1::Dims maxDims = mEngine->getProfileDimensions(0, 0, OptProfileSelector::kMAX);
        mEngineIsFixed = (minDims.d[2] == maxDims.d[2] && minDims.d[3] == maxDims.d[3]);
        mFixedH = minDims.d[2];
        mFixedW = minDims.d[3];
        mMaxDim = maxDims.d[2] > maxDims.d[3] ? maxDims.d[2] : maxDims.d[3];
        if (mEngineIsFixed)
            std::cerr << "[INIT] Engine is FIXED at " << mFixedW << "x" << mFixedH << std::endl;
        else
            std::cerr << "[INIT] Engine is DYNAMIC, MAX=" << mMaxDim << std::endl;
    }
    return true;
}

// ======================== INFER ========================
bool MyIAT::infer(const std::string& img_path) {
    auto t_total = ch::high_resolution_clock::now();
    auto t0 = t_total;

    // ---- Read image ----
    cv::Mat img_input = cv::imread(img_path, cv::IMREAD_UNCHANGED);
    if (img_input.empty()) { std::cerr << "Failed to read " << img_path << std::endl; return false; }
    std::cerr << "input: " << img_input.cols << "x" << img_input.rows << " type=" << img_input.type() << std::endl;

    int origH = img_input.rows, origW = img_input.cols;
    int inputH = origH, inputW = origW;

    // Resize to match engine requirements
    bool didResize = false;
    if (mEngineIsFixed) {
        // Fixed engine: must resize to exact dimensions
        if (inputW != mFixedW || inputH != mFixedH) {
            std::cerr << "Fixed engine " << mFixedW << "x" << mFixedH
                      << ", resizing from " << inputW << "x" << inputH << std::endl;
            cv::resize(img_input, img_input, cv::Size(mFixedW, mFixedH), 0, 0, cv::INTER_LINEAR);
            inputW = mFixedW; inputH = mFixedH;
            didResize = true;
        }
    } else {
        // Dynamic engine: only resize if exceeds MAX
        if (inputW > mMaxDim || inputH > mMaxDim) {
            double scale = (double)mMaxDim / std::max(inputW, inputH);
            int newW = (int)(inputW * scale), newH = (int)(inputH * scale);
            std::cerr << "Exceeds MAX=" << mMaxDim << ", resizing to " << newW << "x" << newH << std::endl;
            cv::resize(img_input, img_input, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
            inputW = newW; inputH = newH;
            didResize = true;
        }
    }

    // ---- CPU Preprocess → pinned memory ----
    int area = inputH * inputW;
    int i = 0;
    if (img_input.type() == CV_8UC3) {
        for (int row = 0; row < inputH; row++) {
            uchar* p = img_input.data + row * img_input.step;
            for (int col = 0; col < inputW; col++, p += 3, i++) {
                mPinnedInput[i] = (float)p[2] / 255.0f;
                mPinnedInput[i + area] = (float)p[1] / 255.0f;
                mPinnedInput[i + area * 2] = (float)p[0] / 255.0f;
            }
        }
    } else if (img_input.type() == CV_16UC3) {
        for (int row = 0; row < inputH; row++) {
            uint16_t* p = (uint16_t*)(img_input.data + row * img_input.step);
            for (int col = 0; col < inputW; col++, p += 3, i++) {
                mPinnedInput[i] = (float)p[2] / 65535.0f;
                mPinnedInput[i + area] = (float)p[1] / 65535.0f;
                mPinnedInput[i + area * 2] = (float)p[0] / 65535.0f;
            }
        }
    } else { std::cerr << "Unsupported type: " << img_input.type() << std::endl; return false; }

    auto t_pre = ch::high_resolution_clock::now();
    std::cerr << "[TIMING] CPU preprocess: " << ch::duration<float, std::milli>(t_pre - t0).count() << " ms" << std::endl;
    t0 = t_pre;

    // ---- Set dynamic dims ----
    nvinfer1::Dims4 inputDims{1, 3, inputH, inputW};
    if (!mContext->setBindingDimensions(0, inputDims)) {
        std::cerr << "ERROR: setBindingDimensions failed" << std::endl; return false;
    }
    for (int b = 0; b < mNbBindings; b++)
        mBufferSizes[b] = samplesCommon::volume(mContext->getBindingDimensions(b));

    bool shapeChanged = (inputH != mCapturedH || inputW != mCapturedW);
    if (shapeChanged && mGraphCaptured) {
        std::cerr << "[GRAPH] Shape changed, invalidating..." << std::endl;
        if (mGraphExec) { cudaGraphExecDestroy(mGraphExec); mGraphExec = nullptr; }
        if (mGraph) { cudaGraphDestroy(mGraph); mGraph = nullptr; }
        mGraphCaptured = false;
    }

    // ---- H2D + GPU Inference + D2H ----
    int inputFloats = 3 * inputH * inputW;

    cudaEvent_t ev_start, ev_stop;
    cudaEventCreate(&ev_start); cudaEventCreate(&ev_stop);

    if (mGraphCaptured) {
        // === CUDA Graph path (H2D+Inference+D2H all in graph) ===
        cudaEventRecord(ev_start, mStream);
        CUDA_CHECK(cudaGraphLaunch(mGraphExec, mStream));
        cudaEventRecord(ev_stop, mStream);
        cudaStreamSynchronize(mStream);
        float gpuMs = 0;
        cudaEventElapsedTime(&gpuMs, ev_start, ev_stop);
        std::cerr << "[TIMING] GPU (graph launch): " << ch::duration<float, std::milli>(ch::high_resolution_clock::now() - t0).count() << " ms" << std::endl;
        std::cerr << "[TIMING] GPU kernel (CUDA event in graph): " << gpuMs << " ms" << std::endl;
    } else {
        // === Warmup run (manual) ===
        CUDA_CHECK(cudaMemcpyAsync(mBuffers[0], mPinnedInput, inputFloats * sizeof(float), cudaMemcpyHostToDevice, mStream));
        cudaEventRecord(ev_start, mStream);
        mContext->enqueueV2(mBuffers.data(), mStream, nullptr);
        CUDA_CHECK(cudaMemcpyAsync(mPinnedOutput, mBuffers[mOutputIdx], inputFloats * sizeof(float), cudaMemcpyDeviceToHost, mStream));
        cudaEventRecord(ev_stop, mStream);
        cudaStreamSynchronize(mStream);

        float gpuMsManual = 0;
        cudaEventElapsedTime(&gpuMsManual, ev_start, ev_stop);
        auto t_gpu = ch::high_resolution_clock::now();
        std::cerr << "[TIMING] GPU (manual): " << ch::duration<float, std::milli>(t_gpu - t0).count() << " ms" << std::endl;
        std::cerr << "[TIMING] GPU kernel (CUDA event): " << gpuMsManual << " ms" << std::endl;
        t0 = t_gpu;

        // Now capture the graph for next time
        std::cerr << "[GRAPH] Capturing CUDA Graph for " << inputW << "x" << inputH << "..." << std::endl;
        cudaError_t capErr = cudaStreamBeginCapture(mStream, cudaStreamCaptureModeGlobal);
        if (capErr != cudaSuccess) {
            std::cerr << "[GRAPH] BeginCapture failed: " << cudaGetErrorString(capErr) << std::endl;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(mBuffers[0], mPinnedInput, inputFloats * sizeof(float), cudaMemcpyHostToDevice, mStream));
            mContext->enqueueV2(mBuffers.data(), mStream, nullptr);
            CUDA_CHECK(cudaMemcpyAsync(mPinnedOutput, mBuffers[mOutputIdx], inputFloats * sizeof(float), cudaMemcpyDeviceToHost, mStream));

            capErr = cudaStreamEndCapture(mStream, &mGraph);
            if (capErr != cudaSuccess) {
                std::cerr << "[GRAPH] EndCapture failed: " << cudaGetErrorString(capErr) << std::endl;
            } else {
                capErr = cudaGraphInstantiate(&mGraphExec, mGraph, nullptr, nullptr, 0);
                if (capErr != cudaSuccess) {
                    std::cerr << "[GRAPH] Instantiate failed: " << cudaGetErrorString(capErr) << std::endl;
                } else {
                    mGraphCaptured = true;
                    mCapturedH = inputH; mCapturedW = inputW;
                    std::cerr << "[GRAPH] Capture SUCCESS for " << inputW << "x" << inputH << std::endl;
                }
            }
        }
    }

    cudaEventDestroy(ev_start); cudaEventDestroy(ev_stop);

    // ---- CPU Postprocess ----
    i = 0;
    cv::Mat img_output = cv::Mat(inputH, inputW, CV_8UC3);
    for (int row = 0; row < inputH; row++) {
        uchar* uc_pixel = img_output.data + row * img_output.step;
        for (int col = 0; col < inputW; col++, uc_pixel += 3, i++) {
            uc_pixel[2] = (uchar)(std::min(1.0f, std::max(0.0f, mPinnedOutput[i])) * 255.0f);
            uc_pixel[1] = (uchar)(std::min(1.0f, std::max(0.0f, mPinnedOutput[i + area])) * 255.0f);
            uc_pixel[0] = (uchar)(std::min(1.0f, std::max(0.0f, mPinnedOutput[i + area * 2])) * 255.0f);
        }
    }

    if (didResize) {
        cv::resize(img_output, img_output, cv::Size(origW, origH), 0, 0, cv::INTER_LINEAR);
    }

    auto t_post = ch::high_resolution_clock::now();
    std::cerr << "[TIMING] CPU postprocess: " << ch::duration<float, std::milli>(t_post - t0).count() << " ms" << std::endl;

    // Save
    std::string out_path = img_path.substr(0, img_path.find_last_of('.')) + "_enhanced.png";
    cv::imwrite(out_path, img_output);
    std::cerr << "[TIMING] Save: " << ch::duration<float, std::milli>(ch::high_resolution_clock::now() - t_post).count() << " ms" << std::endl;
    std::cerr << "[TIMING] ===== TOTAL: " << ch::duration<float, std::milli>(ch::high_resolution_clock::now() - t_total).count() << " ms =====" << std::endl;

    return true;
}

void MyIAT::cleanup() {
    if (mGraphExec) cudaGraphExecDestroy(mGraphExec);
    if (mGraph) cudaGraphDestroy(mGraph);
    if (mStream) cudaStreamDestroy(mStream);
    for (auto& b : mBuffers) { if (b) cudaFree(b); }
    if (mPinnedInput) cudaFreeHost(mPinnedInput);
    if (mPinnedOutput) cudaFreeHost(mPinnedOutput);
}

// ======================== MAIN ========================
int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "./IAT -s [engine] [onnx]" << std::endl;
        std::cerr << "./IAT -d [engine] [img1] [img2] ..." << std::endl;
        return -1;
    }

    std::string mode(argv[1]);
    std::string engine_name(argv[2]);
    samplesCommon::OnnxSampleParams params;
    params.inputTensorNames.push_back("input");
    params.outputTensorNames.push_back("output_enhanced");

    if (mode == "-s") {
        params.onnxFileName = std::string(argv[3]);
        MyIAT iat(params, engine_name);
        return iat.build() ? 0 : -1;
    }

    if (mode == "-d") {
        MyIAT iat(params, engine_name);

        auto t0 = ch::high_resolution_clock::now();
        if (!iat.init()) return -1;
        std::cerr << "[INIT] Time: " << ch::duration<float, std::milli>(ch::high_resolution_clock::now() - t0).count() << " ms" << std::endl;

        for (int i = 3; i < argc; i++) {
            std::cerr << "\n===== Frame " << (i - 2) << ": " << argv[i] << " =====" << std::endl;
            if (!iat.infer(std::string(argv[i]))) return -1;
        }

        iat.cleanup();
        return 0;
    }

    return -1;
}
