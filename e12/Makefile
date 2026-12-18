NVCC ?= /usr/local/cuda/bin/nvcc
FLAGS = -std=c++14 -arch=sm_87 -O3 -I/usr/include/aarch64-linux-gnu
TRT = -lnvinfer -lnvinfer_plugin
.PHONY: all check
all: pair.so pair_test
pair.so: pair.cu ../e11/plugin.cu ../e11/position_v3.cu ../e11/position_io.cuh ../e11/kernels.cuh ../source/fsa_plugin.cu ../e11/spatial_mean.cu
	$(NVCC) $(FLAGS) --fmad=false -Xcompiler -fPIC -shared pair.cu ../e11/spatial_mean.cu $(TRT) -o $@
pair_test: pair_test.cu
	$(NVCC) $(FLAGS) $< $(TRT) -o $@
check: pair_test pair.so
	LD_PRELOAD=$(CURDIR)/pair.so ./pair_test
