NVCC ?= /usr/local/cuda/bin/nvcc
FLAGS = -std=c++14 -arch=sm_87 -O3 -I/usr/include/aarch64-linux-gnu
TRT = -lnvinfer -lnvinfer_plugin
PNG ?= -lpng
APP = -DFRGE_PNG_FAST -Xcompiler -pthread -I/usr/include/opencv4
TEGRA = -I/usr/src/jetson_multimedia_api/include/libjpeg-8b -L/usr/lib/aarch64-linux-gnu/tegra
.PHONY: all check
all: liblocal.so app_cv app_pinned runner
liblocal.so: plugin.cu kernels.cuh ../source/fsa_plugin.cu position_v3.cu position_io.cuh spatial_mean.cu
	$(NVCC) $(FLAGS) --fmad=false -Xcompiler -fPIC -shared plugin.cu spatial_mean.cu $(TRT) -o $@
app_cv: app.cu frge_runner.cu png_fast.hpp
	$(NVCC) $(FLAGS) $(APP) $< $(TRT) -lopencv_core -lopencv_imgcodecs $(PNG) -o $@
app_pinned: app.cu frge_runner.cu png_fast.hpp pinned.hpp
	$(NVCC) $(FLAGS) $(APP) -DPINNED_IO $< $(TRT) -lopencv_core -ljpeg $(PNG) -o $@
app_nv: app.cu frge_runner.cu png_fast.hpp jpeg.hpp
	$(NVCC) $(FLAGS) $(APP) -DNV_ONLY $(TEGRA) $< $(TRT) -lopencv_core -lnvjpeg $(PNG) -o $@
runner: frge_runner.cu
	$(NVCC) $(FLAGS) $< $(TRT) -o $@
life: life.cu
	$(NVCC) $(FLAGS) $< $(TRT) -o $@
check: life liblocal.so
	LD_PRELOAD=$(CURDIR)/liblocal.so ./life
