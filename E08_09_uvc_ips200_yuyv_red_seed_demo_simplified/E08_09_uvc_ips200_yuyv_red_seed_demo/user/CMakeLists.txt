cmake_minimum_required(VERSION 3.5.0)

# 基础路径与项目名称配置
set(CURRENT_DIR ${CMAKE_CURRENT_LIST_DIR})
get_filename_component(PARENT_DIR ${CURRENT_DIR}/.. ABSOLUTE)  
get_filename_component(PROJ_NAME ${PARENT_DIR} NAME)           # 取上级目录名作为项目名

# 交叉编译工具链必须在 project() 之前加载，否则 CMake 缓存会记录宿主机编译器。
include(${CURRENT_DIR}/cross.cmake)

project(${PROJ_NAME} VERSION 0.1.0 LANGUAGES C CXX)

# 【终极优化 1】：强制声明为 Release 模式，自动屏蔽底层所有调试断言 (NDEBUG)
set(CMAKE_BUILD_TYPE "Release")

# 编译参数（龙芯LoongArch适配）
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD_REQUIRED ON)

# 【终极优化 2 & 3】：加入 -ffast-math 和 -flto
# 通用编译优化与龙芯架构参数
set(COMMON_FLAGS "-O3 -ffast-math -flto -march=loongarch64 -mtune=loongarch64 -fPIC -ffunction-sections -fdata-sections -Wall")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${COMMON_FLAGS} -pthread -Wno-delete-non-virtual-dtor -Wno-placement-new")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${COMMON_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -flto -Wl,--gc-sections")

set(LIBRARIES_DIR "")
foreach(candidate_dir
    "${PARENT_DIR}/../libraries"
    "${PARENT_DIR}/../../libraries"
)
    if(EXISTS "${candidate_dir}/zf_common" AND
       EXISTS "${candidate_dir}/zf_device" AND
       EXISTS "${candidate_dir}/zf_driver")
        get_filename_component(LIBRARIES_DIR "${candidate_dir}" ABSOLUTE)
        break()
    endif()
endforeach()

if("${LIBRARIES_DIR}" STREQUAL "")
    message(FATAL_ERROR "未找到 E8_camera/libraries 目录，请检查工程是否放在 E8_camera 下")
endif()

message(STATUS "Using libraries directory: ${LIBRARIES_DIR}")

# OpenCV 只保留给底层 UVC 设备头文件与现有库依赖，目标检测逻辑本身不再使用 OpenCV 算子。
set(CMAKE_PREFIX_PATH "/opt/ls_2k0300_env/opencv_4_10_build")
find_package(OpenCV REQUIRED)

# 头文件路径汇总（拆分TFLM路径）
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    # 业务代码头文件
    ../user 
    ../code 
    ../model
    ${LIBRARIES_DIR}/zf_common
    ${LIBRARIES_DIR}/zf_device
    ${LIBRARIES_DIR}/zf_driver
    ${LIBRARIES_DIR}/zf_components/seekfree_assistant
    
    # TFLM核心头文件（完全拆分）
    ${LIBRARIES_DIR}/zf_components/tflm
    ${LIBRARIES_DIR}/zf_components/tflm/third_party/flatbuffers/include
    ${LIBRARIES_DIR}/zf_components/tflm/third_party/gemmlowp
    ${LIBRARIES_DIR}/zf_components/tflm/third_party/gemmlowp/fixedpoint
    ${LIBRARIES_DIR}/zf_components/tflm/third_party/ruy
    ${LIBRARIES_DIR}/zf_components/tflm/third_party/ruy/ruy
    ${LIBRARIES_DIR}/zf_components/tflm/tensorflow/lite/micro
    ${LIBRARIES_DIR}/zf_components/tflm/tensorflow/lite/micro/kernels
    ${LIBRARIES_DIR}/zf_components/tflm/tensorflow/lite/kernels/internal
    ${LIBRARIES_DIR}/zf_components/tflm/tensorflow/lite/core/api
    ${LIBRARIES_DIR}/zf_components/tflm/tensorflow/lite/core/c
    ${LIBRARIES_DIR}/zf_components/tflm/tensorflow/lite/schema
    ${LIBRARIES_DIR}/zf_components/ncnn/include/ncnn
)

# 静态库路径
link_directories(
    ${LIBRARIES_DIR}/zf_components/tflm/lib
    ${LIBRARIES_DIR}/zf_components/ncnn/lib
)

# 业务源文件
aux_source_directory(../user DIR_SRCS)
aux_source_directory(../code DIR_SRCS)
aux_source_directory(../model DIR_SRCS)
aux_source_directory(${LIBRARIES_DIR}/zf_common DIR_SRCS)
aux_source_directory(${LIBRARIES_DIR}/zf_device DIR_SRCS)
aux_source_directory(${LIBRARIES_DIR}/zf_driver DIR_SRCS)
aux_source_directory(${LIBRARIES_DIR}/zf_components/seekfree_assistant DIR_SRCS)

get_filename_component(ZEBRA_CPP ../code/zebra.cpp ABSOLUTE)
list(FIND DIR_SRCS "${ZEBRA_CPP}" ZEBRA_CPP_INDEX)
if(ZEBRA_CPP_INDEX EQUAL -1)
    list(APPEND DIR_SRCS "${ZEBRA_CPP}")
endif()

# 生成可执行文件 & 配置属性
add_executable(${PROJ_NAME} ${DIR_SRCS})
target_compile_definitions(${PROJ_NAME} PRIVATE ZEBRA_SINGLE_ROW_FRONT_SCAN=1)

# 链接依赖库
target_link_libraries(
${PROJ_NAME} 
${OpenCV_LIBS}
ncnn
tflm          # 链接TFLM静态库（必须）
pthread       # 线程库（TFLM内部使用）
m             # 数学库（算子计算依赖）
)
