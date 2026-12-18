# FRGE · Jetson Orin Nano

推荐使用 [E11 部署目录](e11/) 和 [实测报告](e11/REPORT.md)。Orin Nano 15 W 上，固定检查点的纯引擎均值为 13.085 ms（400×600）和 65.876 ms（1024×1224）。根目录 E07 的命令保持可用。仓库仅发布源码与汇总结果，不含权重、图、引擎、缓存或数据集。

[快速启动](#e11-快速启动) · [优化与实测](#e11-优化与实测) · [E07 兼容入口](#e07-结构与兼容入口)

## E11 快速启动

请在 Jetson 本机运行。另需 libjpeg-turbo 开发包、ONNX、NumPy 及与构建脚本中 SHA256 匹配的两份私有 E07 部署图。图放在 `graphs/fold_400x600.onnx` 及 `graphs/fold_1024x1224.onnx`。只跑一种尺寸时可仅准备和构建对应图。

```sh
make -C e11 -j2 all check
python3 e11/build.py 400x600
python3 e11/build.py 1024x1224
python3 e11/enhance.py ./result images/*.png
```

- 每次传入同一尺寸、主名不同的图像，输出目录须为新路径。输入 RGB 按 0–255 归一化，输出为含高光保护的 PNG。部署入口按整批格式自动选择锁页直写或 OpenCV。单图低延迟场景用 `--serial`。
- 可选 `--decoder cv`、`--decoder pinned`。实验用的 `--decoder nv` 仅支持无旋转的基线 JFIF 4:2:0，须先安装 Jetson Multimedia API 并执行 `make -C e11 app_nv`。它不会用于 PNG。
- 查看 `run.json` 的 `elapsed_ms / images` 得到含首尾排空的平均出图间隔。单帧延迟见 `timing.csv` 的 `latency_ms`。引擎构建目录为 `engines/e11_fmvcg_尺寸`，不会覆盖已有目录。换插件后要重新构建与验证。
- E11 继承当前检查点的注意力近似。新权重请先重复注意力和精度验证。需要原版时直接运行下方 E07 入口。

## E11 优化与实测

在 Jetson Orin Nano 8 GB、15 W、TensorRT 8.5.2 上使用 FP16 混合精度、batch 1 和 CUDA Graph。E10 与 E11 交替测试，每轮预热 30 次，每个版本、每个尺寸共测 200 次。下表为纯引擎耗时，不含解码、传输、高光保护和写盘。E07 是历史对照。

| 高 × 宽 | E07 均值 | E10 均值 | E11 均值 | E11 P95 | 比 E10 降低 |
|---|---:|---:|---:|---:|---:|
| 400×600 | 24.107 ms | 15.169 ms | **13.085 ms** | 13.092 ms | 13.74% |
| 1024×1224 | 124.335 ms | 76.591 ms | **65.876 ms** | 65.952 ms | 13.99% |

### 从逐层耗时到 CUDA 实现

先用 trtexec 对齐逐层耗时和张量布局，再用 Nsight Compute 检查访存与计算。大图上，FSA 和 Mul 后的两次全图重排共耗时约 3.61 ms，SNR 的池化、做差和取绝对值合计约 5.26 ms。E11 保留之前的残差融合、检查点特定的注意力近似、[两阶段 FP32 归约](e11/spatial_mean.cu)和 [2×2 位置卷积复用](e11/position_v3.cu)，进一步改写以下五处。

| 开关 | 瓶颈 | [CUDA 实现](e11/kernels.cuh) | 大图独立节省 |
|---|---|---|---:|
| `f` | FSA 后的重排 | `storeTile` 用共享内存转置，直接按 HWC8 写出 | 2.414 ms |
| `m` | Mul 后的重排 | `mulPacked` 在末块卷积写回时完成布局转换 | 1.442 ms |
| `v` | 纵向滑窗重复读取 | `verticalRows` 一次计算四行，四个 7 行窗口只需读取 10 行 | 2.028 ms |
| `c` | 池化中间张量往返 | `contrast` 融合 AveragePool、Sub、Abs，减少约 80.22 MB 逻辑读写 | 3.865 ms |
| `g` | 单通道门控广播 | `gate` 用 float4 读写，每线程为 8 个 FP16 值复用同一系数 | 1.369 ms |

各项分别从 E10 开始测量。FSA 写出和纵向复用共享同一内核，单项收益不能直接相加。默认组合 `fmvcg` 实测节省 **10.715 ms**。可从 [构建脚本](e11/build.py) 查看图改写，从 [TensorRT 插件](e11/plugin.cu) 查看格式约束和内核调度。复测单项时，构建和推理使用相同的 `--modes` 参数。

### 为什么 GPU 忙碌时 Tensor 管线活动仍然较低

大图独立回放中，SM 活跃周期占 99.46%，Tensor 管线活动按核耗时加权为 8.16%。两者衡量的工作不同。

- **算子构成**。78 次核调用中，Tensor 管线活动超过 10% 的 5 次卷积共占回放时间的 23.8%，组内加权活动为 27.9%，对全网贡献约 6.64 个百分点。10% 仅用于描述分布。自定义插件的机器码未发现矩阵乘指令，部分核仍有非零读数，低值存在归因误差。
- **矩阵形状**。SNR 首层 3×3 卷积由 16 通道降至 4 通道。按逻辑矩阵乘展开，M 为 1,253,376，K 为 144，N 只有 4。该卷积已使用 FP16 隐式矩阵乘，Tensor 管线活动为 39.17%，L2 吞吐为 84.23%。末端颜色变换则是每像素 RGB 乘 3×3 矩阵，当前引擎选用 FP32 FFMA。
- **访存压力**。纵向 FSA 和 SNR 对比度核的 L2 吞吐分别为 90.27% 和 92.12%。E11 将每帧 L2 请求量从 3758.33 MB 降至 3293.58 MB，减少 12.37%。L2 请求量与板端 DRAM 流量口径不同。

剩余大图热点为 FSA 残差（6.696 ms）、SNR 首卷积及激活（5.872 ms）和全局分支卷积（4.206 ms）。下一轮可分别检查横向窗口的计算复用和 TensorRT 卷积实现选择，以整网耗时和精度评估收益。

### 图像流水线与精度验证

[应用端](e11/app.cu) 用两组锁页缓冲让读图、GPU 推理和写盘重叠。大图 PNG 从 OpenCV 串行的 130.215 ms/张降至默认异步的 **70.724 ms/张（14.14 FPS）**。这是连续出图间隔。异步时单张从开始读到写完平均为 158.275 ms，单次请求建议用 `--serial`。

大图 JPEG 串行解码及输入准备实测为 OpenCV 14.062 ms、[Tegra JPEG](e11/jpeg.hpp) 15.519 ms、[libjpeg-turbo 逐行直写锁页内存](e11/pinned.hpp) 12.976 ms。异步后直写与 OpenCV 的整网间隔只差约 0.08 ms。默认对兼容输入采用锁页直写，其他输入回退到 OpenCV。

LOLv2 Real 的 100 对原尺寸图像上，E11 高光保护后 PSNR 为 **23.46263 dB**，SSIM 为 **0.822666**。各单项和组合均通过精度检查，组合相对 E10 的 PNG 最大差异为 1 个灰阶。1024×1224 使用同一批图像放大测试。独立连续运行 1,000 帧，原尺寸和大图 P99 分别为 13.112 ms 和 66.079 ms。详见[完整实验与复现步骤](e11/REPORT.md)。

## E07 结构与兼容入口

模型基于
[IAT](https://github.com/cuiziteng/Illumination-Adaptive-Transformer)，局部分支使用卷积块、条带频域注意力和 SNR 门控，全局分支预测颜色变换与 gamma。

- `frge.py`：PyTorch 推理结构。使用 `FRGE().eval()`，加载匹配的 state dict。输入是归一化到 [-1,1] 的 NCHW RGB，返回乘性分量、加性分量及增强图。高光保护在推理图外执行。
- `source/`：TensorRT 半精度 FSA 与位置卷积插件、CUDA Graph 推理、FP32 高光保护和 PNG 输出。部署图内置归一化，接收 [0,1] RGB。
- `fuse_position.py` 和 `build_engine.py`：从已有 E06 部署图融合位置卷积，或直接用 E07 图构建引擎。普通 PyTorch 导出的 ONNX 不含所需的 FSA 插件和折叠结构。

### E07 编译与运行

目标环境：Jetson Orin Nano（SM 87），CUDA 11.4，TensorRT 8.5，OpenCV 4、libpng 开发包，Python 3、Pillow。仅模型定义需要 PyTorch；图融合另需 ONNX 和 NumPy。

```sh
make -j2
python3 enhance.py ./output frame.png
```

运行前将可信的本机引擎放在 `engines/fold_400x600.engine` 或 `engines/fold_1024x1224.engine`。目录名须为新路径；同批输入尺寸一致、文件主名各异。宽×高支持 600×400 和 1224×1024，不自动缩放。

如需重建引擎，先备好私有部署图。已有 fold 图可跳过第二行：

```sh
mkdir -p graphs
python3 fuse_position.py graphs/e06_400x600.onnx graphs/fold_400x600.onnx
python3 build_engine.py 400x600
```

另一尺寸将上述高×宽改为 1024x1224。构建完成后会替换该尺寸的本地引擎。权重、ONNX、引擎、缓存和图片均不随源码分发。
