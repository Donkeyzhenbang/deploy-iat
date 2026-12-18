NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_87
FLAGS = -O3 -arch=$(ARCH) -std=c++14 -I/usr/include/aarch64-linux-gnu
LIBS = -lnvinfer -lnvinfer_plugin -lcudart

.PHONY: all
all: libiat_fsa_half2.so libfrge_position_v1.so frge_app_fastpng

libiat_fsa_half2.so: source/fsa_plugin.cu
	$(NVCC) $(FLAGS) --fmad=false -DIAT_FSA_HALF2 -shared -Xcompiler -fPIC $< -o $@ $(LIBS)

libfrge_position_v1.so: source/position_plugin.cu
	$(NVCC) $(FLAGS) --fmad=false -shared -Xcompiler -fPIC $< -o $@ $(LIBS)

frge_app_fastpng: source/inference.cu source/kernels.cuh source/png_fast.hpp
	$(NVCC) $(FLAGS) -DFRGE_PNG_FAST -I/usr/include/opencv4 $< -o $@ $(LIBS) -lopencv_core -lopencv_imgcodecs -lpng
