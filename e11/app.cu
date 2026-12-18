// Reuse the independently validated FP32 LHP kernels; retain the raw runner.
#define main raw_runner_main
#include "frge_runner.cu"
#undef main
#include <opencv2/opencv.hpp>
#include <sys/stat.h>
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
    b[3 * i + 2 - c] = (unsigned char)__float2int_rn(fminf(1.f, fmaxf(0.f, x[c * n + i])) * 255.f);
}
#ifdef NV_ONLY
#include "jpeg.hpp"
#elif defined(PINNED_IO)
#include "pinned.hpp"
#endif
#include <future>
#include <set>
// Full-range JFIF colour and centred chroma, integer coefficients as in the
// common fancy-upsampling JPEG path. Raw IDCT may still differ by one count.
__device__ int chroma(const unsigned char* p, int x, int y, int w, int h) {
  int u = x / 2, v = y / 2, a = min(w - 1, max(0, u + (x % 2 ? 1 : -1))),
      b = min(h - 1, max(0, v + (y % 2 ? 1 : -1)));
  return (9 * p[v * w + u] + 3 * p[v * w + a] + 3 * p[b * w + u] + p[b * w + a] +
          (x % 2 ? 7 : 8)) >>
         4;
}
__global__ void from_jpeg(const unsigned char* p, float* rgb, int h, int w) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, n = h * w;
  if (i >= n) return;
  int x = i % w, y = i / w, Y = p[i];
  int cb = chroma(p + n, x, y, w / 2, h / 2) - 128,
      cr = chroma(p + n + n / 4, x, y, w / 2, h / 2) - 128;
  int r = Y + ((91881 * cr + 32768) >> 16), g = Y + ((-22554 * cb - 46802 * cr + 32768) >> 16),
      b = Y + ((116130 * cb + 32768) >> 16);
  rgb[i] = float(min(255, max(0, r))) / 255.f;
  rgb[i + n] = float(min(255, max(0, g))) / 255.f;
  rgb[i + 2 * n] = float(min(255, max(0, b))) / 255.f;
}
using Clock = std::chrono::steady_clock;
struct Record {
  Clock::time_point start, decoded, done, writing, end;
  float gpu = 0;
};
struct Slot {
  unsigned char *in = nullptr, *out = nullptr;
  cudaGraphExec_t exec = nullptr;
  ~Slot() {
    if (exec) cudaGraphExecDestroy(exec);
    if (in) cudaFreeHost(in);
    if (out) cudaFreeHost(out);
  }
};
int main(int argc, char** argv) try {
  if (argc != 9) throw std::runtime_error("engine H W image_list output_dir warmup async nvjpeg");
  const auto process_start = std::chrono::steady_clock::now();
  int h = std::stoi(argv[2]), w = std::stoi(argv[3]), warm = std::stoi(argv[6]), n = h * w;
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
  std::unique_ptr<nvinfer1::ICudaEngine> en(rt->deserializeCudaEngine(blob.data(), blob.size()));
  if (!en || en->getNbBindings() != 2) throw std::runtime_error("requires two bindings");
  std::unique_ptr<nvinfer1::IExecutionContext> ctx(en->createExecutionContext());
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
    if (d.nbDims != 4 || d.d[0] != 1 || d.d[1] != 3 || d.d[2] != h || d.d[3] != w)
      throw std::runtime_error("unexpected dimensions");
    buffers[i].alloc(3 * n);
    bindings[i] = buffers[i].p;
  }
  bool overlap = std::stoi(argv[7]) != 0, nv = std::stoi(argv[8]) != 0;
#ifdef NV_ONLY
  if (!nv) throw std::runtime_error("NV-only executable");
#else
  if (nv) throw std::runtime_error("Use the dedicated NV-only executable");
#endif
  if (!((h == 400 && w == 600) || (h == 1024 && w == 1224)))
    throw std::runtime_error("unknown resolution");
  std::set<std::string> seen;
  std::vector<std::string> names;
  for (auto& f : files) {
    auto v = f.substr(f.find_last_of('/') + 1);
    v = v.substr(0, v.find_last_of('.'));
    if (v.empty() || !seen.insert(v).second) throw std::runtime_error("empty/duplicate stem");
    names.push_back(dir + "/" + v + ".png");
  }
  cv::setNumThreads(1);
#ifdef NV_ONLY
  std::unique_ptr<NvJpegInput> jpeg;
  if (nv) jpeg.reset(new NvJpegInput(h, w));
#endif
  mask.alloc(n);
  tmp.alloc(n);
  protected_out.alloc(3 * n);
  unsigned char *dev_in, *dev_out;
  int bytes = nv ? 3 * n / 2 : 3 * n;
  ck(cudaMalloc(&dev_in, bytes));
  ck(cudaMalloc(&dev_out, 3 * n));
  cudaStream_t stream;
  ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  int kernel = std::max(1, int(std::nearbyint(std::min(h, w) * .02)));
  kernel += 1 - kernel % 2;
  int r = kernel / 2, blocks = (n + 255) / 256;
  Slot slots[2];
  int depth = overlap ? 2 : 1;
  for (int j = 0; j < depth; j++) {
    auto& t = slots[j];
    ck(cudaMallocHost(&t.in, bytes));
    ck(cudaMallocHost(&t.out, 3 * n));
    std::fill(t.in, t.in + bytes, 32);
    auto pipeline = [&]() {
      ck(cudaMemcpyAsync(dev_in, t.in, bytes, cudaMemcpyHostToDevice, stream));
      if (nv)
        from_jpeg<<<blocks, 256, 0, stream>>>(dev_in, buffers[in].p, h, w);
      else
        from_bgr<<<blocks, 256, 0, stream>>>(dev_in, buffers[in].p, n);
      if (!ctx->enqueueV2(bindings, stream, nullptr)) throw std::runtime_error("enqueue failed");
      mask_kernel<<<blocks, 256, 0, stream>>>(buffers[in].p, buffers[out].p, mask.p, n);
      horizontal<<<blocks, 256, 0, stream>>>(mask.p, tmp.p, h, w, r);
      vertical_blend<<<blocks, 256, 0, stream>>>(buffers[in].p, buffers[out].p, tmp.p,
                                                 protected_out.p, h, w, r);
      to_bgr<<<blocks, 256, 0, stream>>>(protected_out.p, dev_out, n);
      ck(cudaGetLastError());
      ck(cudaMemcpyAsync(t.out, dev_out, 3 * n, cudaMemcpyDeviceToHost, stream));
    };
    pipeline();
    ck(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    pipeline();
    ck(cudaStreamEndCapture(stream, &graph));
    ck(cudaGraphInstantiate(&t.exec, graph, nullptr, nullptr, 0));
    ck(cudaGraphDestroy(graph));
  }
  for (int i = 0; i < warm; i++) {
    ck(cudaGraphLaunch(slots[i % depth].exec, stream));
    ck(cudaStreamSynchronize(stream));
  }
  cudaEvent_t a, b;
  ck(cudaEventCreate(&a));
  ck(cudaEventCreate(&b));
  std::vector<Record> rec(files.size());
  auto decode = [&](size_t i) {
    rec[i].start = Clock::now();
    auto ptr = slots[i % depth].in;
#ifdef NV_ONLY
    // One fresh decoder per JPEG for the Tegra path.
    jpeg->read(files[i], ptr);
#elif defined(PINNED_IO)
    pinned::read(files[i], ptr, h, w);
#else
    {
      cv::Mat img = cv::imread(files[i], cv::IMREAD_COLOR);
      if (img.rows != h || img.cols != w || img.type() != CV_8UC3)
        throw std::runtime_error("shape mismatch " + files[i]);
      for (int row = 0; row < h; row++) memcpy(ptr + row * w * 3, img.ptr(row), w * 3);
    }
#endif
    rec[i].decoded = Clock::now();
  };
  auto save = [&](size_t i) {
    rec[i].writing = Clock::now();
    save_png_fast(names[i], cv::Mat(h, w, CV_8UC3, slots[i % depth].out));
    rec[i].end = Clock::now();
  };
  // A slot's input is free at GPU completion. Its output can be reused only
  // after the preceding writer has finished. Always join before propagating errors.
  std::future<void> reader, writer;
  const auto ready = Clock::now();
  for (size_t i = 0; i < files.size(); i++) {
    if (reader.valid())
      reader.get();
    else
      decode(i);
    if (overlap && i + 1 < files.size()) reader = std::async(std::launch::async, decode, i + 1);
    ck(cudaEventRecord(a, stream));
    ck(cudaGraphLaunch(slots[i % depth].exec, stream));
    ck(cudaEventRecord(b, stream));
    ck(cudaEventSynchronize(b));
    ck(cudaEventElapsedTime(&rec[i].gpu, a, b));
    rec[i].done = Clock::now();
    if (writer.valid()) writer.get();
    if (overlap)
      writer = std::async(std::launch::async, save, i);
    else
      save(i);
  }
  if (writer.valid()) writer.get();
  const auto finish = Clock::now();
  auto ms = [](auto x, auto y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
  std::ofstream csv(dir + "/timing.csv");
  csv << "index,decode_ms,gpu_ms,save_ms,latency_ms,begin_ms,end_ms\n" << std::setprecision(10);
  for (size_t i = 0; i < rec.size(); ++i) {
    auto& t = rec[i];
    csv << i << ',' << ms(t.start, t.decoded) << ',' << t.gpu << ',' << ms(t.writing, t.end) << ','
        << ms(t.start, t.end) << ',' << ms(ready, t.start) << ',' << ms(ready, t.end) << '\n';
  }
  std::ofstream meta(dir + "/run.json");
  meta << std::setprecision(12) << "{\"startup_ms\":" << ms(process_start, ready)
       << ",\"images\":" << files.size() << ",\"warmup\":" << warm
       << ",\"elapsed_ms\":" << ms(ready, finish) << ",\"overlap\":" << overlap
       << ",\"nvjpeg\":" << nv << "}\n";
  ck(cudaEventDestroy(a));
  ck(cudaEventDestroy(b));
  ck(cudaStreamDestroy(stream));
  ck(cudaFree(dev_in));
  ck(cudaFree(dev_out));
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
