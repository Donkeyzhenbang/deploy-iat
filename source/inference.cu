#include <sys/stat.h>

#include <opencv2/opencv.hpp>

#include "kernels.cuh"
#ifdef FRGE_PNG_FAST
#include "png_fast.hpp"
#endif

__global__ void from_bgr(const unsigned char* b, float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  for (int c = 0; c < 3; c++) x[c * n + i] = float(b[3 * i + 2 - c]) / 255.f;
}
__global__ void to_bgr(const float* x, unsigned char* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  for (int c = 0; c < 3; c++)
    b[3 * i + 2 - c] = (unsigned char)__float2int_rn(
        fminf(1.f, fmaxf(0.f, x[c * n + i])) * 255.f);
}
int main(int argc, char** argv) try {
  if (argc != 7)
    throw std::runtime_error("engine H W image_list output_dir warmup");
  int h = std::stoi(argv[2]), w = std::stoi(argv[3]), warm = std::stoi(argv[6]),
      n = h * w;
  if (h < 1 || w < 1 || warm < 0) throw std::runtime_error("invalid arguments");
  std::string dir = argv[5];
  if (mkdir(dir.c_str(), 0755) != 0)
    throw std::runtime_error("output directory exists or cannot be created");
  std::ifstream list(argv[4]);
  if (!list) throw std::runtime_error("list missing");
  std::vector<std::string> files;
  std::string line;
  while (std::getline(list, line))
    if (!line.empty()) files.push_back(line);
  if (files.empty()) throw std::runtime_error("empty image list");
  Logger log;
  initLibNvInferPlugins(&log, "");
  std::ifstream f(argv[1], std::ios::binary);
  if (!f) throw std::runtime_error("engine missing");
  std::vector<char> blob((std::istreambuf_iterator<char>(f)), {});
  std::unique_ptr<nvinfer1::IRuntime> rt(nvinfer1::createInferRuntime(log));
  std::unique_ptr<nvinfer1::ICudaEngine> en(
      rt->deserializeCudaEngine(blob.data(), blob.size()));
  if (!en || en->getNbBindings() != 2)
    throw std::runtime_error("requires two bindings");
  std::unique_ptr<nvinfer1::IExecutionContext> ctx(
      en->createExecutionContext());
  int in = en->getBindingIndex("input"), out = 1 - in;
  if (in < 0 || !en->bindingIsInput(in) || en->bindingIsInput(out))
    throw std::runtime_error("I/O mismatch");
  if (!ctx->setBindingDimensions(in, nvinfer1::Dims4{1, 3, h, w}))
    throw std::runtime_error("shape rejected");
  Dev buffers[2], mask, tmp, protected_out;
  void* bindings[2];
  for (int i = 0; i < 2; i++) {
    if (en->getBindingDataType(i) != nvinfer1::DataType::kFLOAT ||
        en->getBindingFormat(i) != nvinfer1::TensorFormat::kLINEAR)
      throw std::runtime_error("requires FP32 LINEAR");
    auto d = ctx->getBindingDimensions(i);
    if (d.nbDims != 4 || d.d[0] != 1 || d.d[1] != 3 || d.d[2] != h ||
        d.d[3] != w)
      throw std::runtime_error("unexpected dimensions");
    buffers[i].alloc(3 * n);
    bindings[i] = buffers[i].p;
  }
  mask.alloc(n);
  tmp.alloc(n);
  protected_out.alloc(3 * n);
  unsigned char *host_in, *host_out, *dev_in, *dev_out;
  ck(cudaMallocHost(&host_in, 3 * n));
  ck(cudaMallocHost(&host_out, 3 * n));
  ck(cudaMalloc(&dev_in, 3 * n));
  ck(cudaMalloc(&dev_out, 3 * n));
  std::fill(host_in, host_in + 3 * n, 32);
  cudaStream_t stream;
  ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  int kernel = std::max(1, int(std::nearbyint(std::min(h, w) * .02)));
  kernel += 1 - kernel % 2;
  int r = kernel / 2, blocks = (n + 255) / 256;
  auto pipeline = [&]() {
    ck(cudaMemcpyAsync(dev_in, host_in, 3 * n, cudaMemcpyHostToDevice, stream));
    from_bgr<<<blocks, 256, 0, stream>>>(dev_in, buffers[in].p, n);
    if (!ctx->enqueueV2(bindings, stream, nullptr))
      throw std::runtime_error("enqueue failed");
    mask_kernel<<<blocks, 256, 0, stream>>>(buffers[in].p, buffers[out].p,
                                            mask.p, n);
    horizontal<<<blocks, 256, 0, stream>>>(mask.p, tmp.p, h, w, r);
    vertical_blend<<<blocks, 256, 0, stream>>>(buffers[in].p, buffers[out].p,
                                               tmp.p, protected_out.p, h, w, r);
    to_bgr<<<blocks, 256, 0, stream>>>(protected_out.p, dev_out, n);
    ck(cudaGetLastError());
    ck(cudaMemcpyAsync(host_out, dev_out, 3 * n, cudaMemcpyDeviceToHost,
                       stream));
  };
  pipeline();
  ck(cudaStreamSynchronize(stream));
  cudaGraph_t graph;
  cudaGraphExec_t executable;
  ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  pipeline();
  ck(cudaStreamEndCapture(stream, &graph));
  ck(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  for (int i = 0; i < warm; i++) {
    ck(cudaGraphLaunch(executable, stream));
    ck(cudaStreamSynchronize(stream));
  }
  for (size_t i = 0; i < files.size(); i++) {
    cv::Mat img = cv::imread(files[i], cv::IMREAD_COLOR);
    if (img.rows != h || img.cols != w || img.type() != CV_8UC3)
      throw std::runtime_error("shape mismatch; no implicit resize: " +
                               files[i]);
    for (int row = 0; row < h; row++)
      memcpy(host_in + row * w * 3, img.ptr(row), w * 3);
    ck(cudaGraphLaunch(executable, stream));
    ck(cudaStreamSynchronize(stream));
    cv::Mat result(h, w, CV_8UC3, host_out);
    std::string name = files[i].substr(files[i].find_last_of('/') + 1);
    name = name.substr(0, name.find_last_of('.'));
#ifdef FRGE_PNG_FAST
    save_png_fast(dir + "/" + name + ".png", result);
#else
    if (!cv::imwrite(dir + "/" + name + ".png", result,
                     {cv::IMWRITE_PNG_COMPRESSION, 0}))
      throw std::runtime_error("save failed");
#endif
  }
  ck(cudaGraphExecDestroy(executable));
  ck(cudaGraphDestroy(graph));
  ck(cudaStreamDestroy(stream));
  ck(cudaFree(dev_in));
  ck(cudaFree(dev_out));
  ck(cudaFreeHost(host_in));
  ck(cudaFreeHost(host_out));
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
