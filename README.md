# FRGE · Jetson Orin Nano

推荐使用 [E11 部署目录](e11/) 和 [实测报告](e11/REPORT.md)。Orin Nano 15 W 上，固定检查点的纯引擎均值为 13.085 ms（400×600）和 65.876 ms（1024×1224）。根目录 E07 的命令保持可用。仓库仅发布源码与汇总结果，不含权重、图、引擎、缓存或数据集。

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
