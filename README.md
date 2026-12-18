# FRGE · Jetson Orin Nano

本仓库沿用 deploy-iat 的提交历史，当前代码对应 FRGE E07。模型基于
[IAT](https://github.com/cuiziteng/Illumination-Adaptive-Transformer)，局部分支使用卷积块、条带频域注意力和 SNR 门控，全局分支预测颜色变换与 gamma。

- `frge.py`：PyTorch 推理结构。使用 `FRGE().eval()`，加载匹配的 state dict。输入是归一化到 [-1,1] 的 NCHW RGB，返回乘性分量、加性分量及增强图。高光保护在推理图外执行。
- `source/`：TensorRT 半精度 FSA 与位置卷积插件、CUDA Graph 推理、FP32 高光保护和 PNG 输出。部署图内置归一化，接收 [0,1] RGB。
- `fuse_position.py` 和 `build_engine.py`：从已有 E06 部署图融合位置卷积，或直接用 E07 图构建引擎。普通 PyTorch 导出的 ONNX 不含所需的 FSA 插件和折叠结构。

## 编译与运行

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
