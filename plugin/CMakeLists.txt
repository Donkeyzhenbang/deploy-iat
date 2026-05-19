cmake_minimum_required(VERSION 3.10)
project(FusedAttnPlugin LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_ARCHITECTURES 87)

include_directories(/usr/include/aarch64-linux-gnu)
link_directories(/usr/lib/aarch64-linux-gnu)
include_directories(/usr/local/cuda/include)
link_directories(/usr/local/cuda/lib64)
include_directories(${CMAKE_SOURCE_DIR})

# Plugin shared library
add_library(fused_attn_plugin SHARED fused_attn.cu trt_plugin.cpp)
target_link_libraries(fused_attn_plugin nvinfer cudart cuda)
set_target_properties(fused_attn_plugin PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)

# Engine builder executable
add_executable(build_engine build_engine.cpp)
target_link_libraries(build_engine nvinfer nvonnxparser cudart fused_attn_plugin)
