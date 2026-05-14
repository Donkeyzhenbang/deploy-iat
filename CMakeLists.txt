cmake_minimum_required(VERSION 2.6)

project(IAT)

add_definitions(-std=c++11)

set(SAMPLES_COMMON_SOURCES "/home/mv/sjq/common")
set(SAMPLES_COMMON_LOGGER "/home/mv/sjq/common/logger.cpp")

# common
include_directories(${SAMPLES_COMMON_SOURCES})

# cuda
include_directories(/usr/local/cuda/include)
link_directories(/usr/local/cuda/lib64)
# tensorrt
include_directories(/usr/include/aarch64-linux-gnu/)
link_directories(/usr/lib/aarch64-linux-gnu/)
# opencv
# include_directories(/usr/include/opencv4)
# link_directories(/usr/lib/aarch64-linux-gnu/)
find_package(OpenCV REQUIRED)

add_executable(IAT ${PROJECT_SOURCE_DIR}/iat.cpp ${SAMPLES_COMMON_LOGGER})

target_link_libraries(IAT nvinfer)
target_link_libraries(IAT nvinfer_plugin)
target_link_libraries(IAT cudart)
target_link_libraries(IAT nvonnxparser)
target_link_libraries(${PROJECT_NAME} ${OpenCV_LIBS})

# add_definitions(-O2 -pthread)

