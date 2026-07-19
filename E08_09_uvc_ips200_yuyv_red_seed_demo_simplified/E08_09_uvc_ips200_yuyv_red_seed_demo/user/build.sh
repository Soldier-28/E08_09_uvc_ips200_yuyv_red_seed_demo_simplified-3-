#!/bin/bash
# 脚本功能：编译 -> 上传；需要时可手动加 --run 后自动运行

export PATH=/opt/ls_2k0300_env/loongson-gnu-toolchain-8.3-x86_64-loongarch64-linux-gnu-rc1.6/bin:$PATH
TOOLCHAIN_DIR="/opt/ls_2k0300_env/loongson-gnu-toolchain-8.3-x86_64-loongarch64-linux-gnu-rc1.6"
EXPECTED_C_COMPILER="${TOOLCHAIN_DIR}/bin/loongarch64-linux-gnu-gcc"
EXPECTED_CXX_COMPILER="${TOOLCHAIN_DIR}/bin/loongarch64-linux-gnu-g++"

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_DIR="$(cd "${WORK_DIR}/.." && pwd)"
PROJ_NAME="$(basename "${PROJ_DIR}")"
OUT_DIR="${PROJ_DIR}/out"
USER_DIR="${PROJ_DIR}/user"
MODEL_DIR="${PROJ_DIR}/model"

# ================= 用户最常修改的网络参数 =================
# 板卡 SSH 上传地址

REMOTE_IP_DEFAULT="172.20.10.9"
# 上位机 viewer 的电脑 IP 和 UDP 端口
VIEWER_IP_DEFAULT="192.168.5.33"
VIEWER_PORT_DEFAULT="19090"

# REMOTE_IP_DEFAULT="192.168.5.22"
# # 上位机 viewer 的电脑 IP 和 UDP 端口
# VIEWER_IP_DEFAULT="192.168.5.18"
# VIEWER_PORT_DEFAULT="19090"

# REMOTE_IP_DEFAULT="172.20.10.8"
# # 上位机 viewer 的电脑 IP 和 UDP 端口
# VIEWER_IP_DEFAULT="172.20.10.3"
# VIEWER_PORT_DEFAULT="19090"
# ========================================================

REMOTE_IP=""
REMOTE_USER="root"
REMOTE_PATH="/home/root/"
REMOTE_LOG_FILE=""

AUTO_RUN="0"
CLEAN_BUILD="0"
VIEWER_IP="${VIEWER_IP_DEFAULT}"
VIEWER_PORT="${VIEWER_PORT_DEFAULT}"
CROP_BOTTOM_ROWS_DEFAULT="65"
CHUNK_SIZE=""
VIEWER_FRAME_STEP=""
META_STEP=""
TARGET_AI_INTERVAL_MS=""
TARGET_AI_THREADS=""
AUTO_EXPOSURE=""
EXPOSURE_VALUE=""
CAPTURE_TARGET_SAMPLES="0"
CAPTURE_STEP=""
CAPTURE_INTERVAL_MS=""
CAPTURE_MAX=""
CAPTURE_TARGET_LABEL=""
CROP_BOTTOM_ROWS="${CROP_BOTTOM_ROWS_DEFAULT}"
NO_VIEWER="0"
NO_CONTROL_THREAD="0"
NO_TARGET_DETECT="0"
TARGET_AI_MODEL_PREFIX=""

MAKE_JOBS="$(nproc)"
TARGET_FILE="${OUT_DIR}/${PROJ_NAME}"

error_exit() {
    echo -e "\033[31m[ERROR] $1\033[0m"
    exit 1
}

info_echo() {
    echo -e "\033[32m[INFO] $1\033[0m"
}

clean_out_dir() {
    find "${OUT_DIR}" -mindepth 1 -maxdepth 1 -exec rm -rf {} + || error_exit "清理 out 目录失败"
}

read_cmake_cache_value() {
    local key="$1"
    sed -n "s/^${key}:[^=]*=//p" "${OUT_DIR}/CMakeCache.txt" | head -n 1
}

read_cmakefiles_compiler() {
    local lang="$1"
    local compiler_file=""
    compiler_file="$(find "${OUT_DIR}/CMakeFiles" -path "*/CMake${lang}Compiler.cmake" -print -quit 2>/dev/null)"
    if [ -n "${compiler_file}" ]; then
        sed -n "s/^set(CMAKE_${lang}_COMPILER \"\\(.*\\)\")/\\1/p" "${compiler_file}" | head -n 1
    fi
}

show_usage() {
    echo "用法: bash ./build.sh [板卡IP] [选项]"
    echo "常用默认值可直接编辑本脚本顶部："
    echo "  REMOTE_IP_DEFAULT=${REMOTE_IP_DEFAULT}"
    echo "  VIEWER_IP_DEFAULT=${VIEWER_IP_DEFAULT}"
    echo "  VIEWER_PORT_DEFAULT=${VIEWER_PORT_DEFAULT}"
    echo "  CROP_BOTTOM_ROWS_DEFAULT=${CROP_BOTTOM_ROWS_DEFAULT}"
    echo
    echo "可选参数："
    echo "  --viewer-ip <ip>        覆盖上位机 viewer 的电脑 IP"
    echo "  --viewer-port <port>    覆盖上位机 viewer 的 UDP 端口"
    echo "  --viewer-frame-step <n>"
    echo "  --chunk-size <bytes>"
    echo "  --meta-step <n>"
    echo "  --target-ai-interval-ms <n>"
    echo "  --target-ai-threads <n>"
    echo "  --auto-exposure <0|1>"
    echo "  --exposure <value>"
    echo "  --capture-target-samples"
    echo "  --capture-step <n>"
    echo "  --capture-interval-ms <n>"
    echo "  --capture-max <n>"
    echo "  --capture-target-label <ambulance|armoured|explosive|firearms|first_aid_kit|telescope>"
    echo "  --interactive-capture"
    echo "  --crop-bottom-rows <n>"
    echo "  --no-viewer                 关闭 UDP viewer 发送"
    echo "  --no-control-thread        只跑视觉链路，不启动底盘控制线程"
    echo "  --no-target-detect         关闭红色目标检测"
    echo "  --clean"
    echo "  --run                     上传后在板端后台启动程序"
    echo
    echo "说明：默认只编译并上传，不运行板端程序。"
    echo "说明：上位机录屏时会自动保存 viewer 收到的 UDP 数据包，build.sh 不再负责抓包。"
}

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help)
            show_usage
            exit 0
            ;;
        --clean)
            CLEAN_BUILD="1"
            ;;
        --run)
            AUTO_RUN="1"
            ;;
        --no-run)
            AUTO_RUN="0"
            ;;
        --viewer-ip)
            shift
            [ $# -gt 0 ] || error_exit "--viewer-ip 缺少参数"
            VIEWER_IP="$1"
            ;;
        --viewer-port)
            shift
            [ $# -gt 0 ] || error_exit "--viewer-port 缺少参数"
            VIEWER_PORT="$1"
            ;;
        --viewer-frame-step)
            shift
            [ $# -gt 0 ] || error_exit "--viewer-frame-step 缺少参数"
            VIEWER_FRAME_STEP="$1"
            ;;
        --chunk-size)
            shift
            [ $# -gt 0 ] || error_exit "--chunk-size 缺少参数"
            CHUNK_SIZE="$1"
            ;;
        --meta-step)
            shift
            [ $# -gt 0 ] || error_exit "--meta-step 缺少参数"
            META_STEP="$1"
            ;;
        --target-ai-interval-ms)
            shift
            [ $# -gt 0 ] || error_exit "--target-ai-interval-ms 缺少参数"
            TARGET_AI_INTERVAL_MS="$1"
            ;;
        --target-ai-threads)
            shift
            [ $# -gt 0 ] || error_exit "--target-ai-threads 缺少参数"
            TARGET_AI_THREADS="$1"
            ;;
        --auto-exposure)
            shift
            [ $# -gt 0 ] || error_exit "--auto-exposure 缺少参数"
            AUTO_EXPOSURE="$1"
            ;;
        --exposure)
            shift
            [ $# -gt 0 ] || error_exit "--exposure 缺少参数"
            EXPOSURE_VALUE="$1"
            ;;
        --capture-target-samples)
            CAPTURE_TARGET_SAMPLES="1"
            ;;
        --capture-step)
            shift
            [ $# -gt 0 ] || error_exit "--capture-step 缺少参数"
            CAPTURE_STEP="$1"
            ;;
        --capture-interval-ms)
            shift
            [ $# -gt 0 ] || error_exit "--capture-interval-ms 缺少参数"
            CAPTURE_INTERVAL_MS="$1"
            ;;
        --capture-max)
            shift
            [ $# -gt 0 ] || error_exit "--capture-max 缺少参数"
            CAPTURE_MAX="$1"
            ;;
        --capture-target-label)
            shift
            [ $# -gt 0 ] || error_exit "--capture-target-label 缺少参数"
            CAPTURE_TARGET_LABEL="$1"
            ;;
        --target-ai-model-prefix)
            shift
            [ $# -gt 0 ] || error_exit "--target-ai-model-prefix 缺少参数"
            TARGET_AI_MODEL_PREFIX="$1"
            ;;
        --crop-bottom-rows)
            shift
            [ $# -gt 0 ] || error_exit "--crop-bottom-rows 缺少参数"
            CROP_BOTTOM_ROWS="$1"
            ;;
        --no-viewer)
            NO_VIEWER="1"
            ;;
        --no-control-thread)
            NO_CONTROL_THREAD="1"
            ;;
        --no-target-detect)
            NO_TARGET_DETECT="1"
            ;;
        --*)
            error_exit "未知参数：$1"
            ;;
        *)
            if [ -z "${REMOTE_IP}" ]; then
                REMOTE_IP="$1"
            else
                error_exit "多余的位置参数：$1"
            fi
            ;;
    esac
    shift
done

if [ -z "${REMOTE_IP}" ]; then
    REMOTE_IP="${REMOTE_IP_DEFAULT}"
fi

RUN_ARGS=""
if [ -n "${VIEWER_IP}" ]; then
    RUN_ARGS="${RUN_ARGS} --viewer-ip ${VIEWER_IP}"
fi
if [ -n "${VIEWER_PORT}" ]; then
    RUN_ARGS="${RUN_ARGS} --viewer-port ${VIEWER_PORT}"
fi
if [ -n "${VIEWER_FRAME_STEP}" ]; then
    RUN_ARGS="${RUN_ARGS} --viewer-frame-step ${VIEWER_FRAME_STEP}"
fi
if [ -n "${CHUNK_SIZE}" ]; then
    RUN_ARGS="${RUN_ARGS} --chunk-size ${CHUNK_SIZE}"
fi
if [ -n "${META_STEP}" ]; then
    RUN_ARGS="${RUN_ARGS} --meta-step ${META_STEP}"
fi
if [ -n "${TARGET_AI_INTERVAL_MS}" ]; then
    RUN_ARGS="${RUN_ARGS} --target-ai-interval-ms ${TARGET_AI_INTERVAL_MS}"
fi
if [ -n "${TARGET_AI_THREADS}" ]; then
    RUN_ARGS="${RUN_ARGS} --target-ai-threads ${TARGET_AI_THREADS}"
fi
if [ -n "${AUTO_EXPOSURE}" ]; then
    RUN_ARGS="${RUN_ARGS} --auto-exposure ${AUTO_EXPOSURE}"
fi
if [ -n "${EXPOSURE_VALUE}" ]; then
    RUN_ARGS="${RUN_ARGS} --exposure ${EXPOSURE_VALUE}"
fi
if [ "${CAPTURE_TARGET_SAMPLES}" = "1" ]; then
    RUN_ARGS="${RUN_ARGS} --capture-target-samples"
fi
if [ -n "${CAPTURE_STEP}" ]; then
    RUN_ARGS="${RUN_ARGS} --capture-step ${CAPTURE_STEP}"
fi
if [ -n "${CAPTURE_INTERVAL_MS}" ]; then
    RUN_ARGS="${RUN_ARGS} --capture-interval-ms ${CAPTURE_INTERVAL_MS}"
fi
if [ -n "${CAPTURE_MAX}" ]; then
    RUN_ARGS="${RUN_ARGS} --capture-max ${CAPTURE_MAX}"
fi
if [ -n "${CAPTURE_TARGET_LABEL}" ]; then
    RUN_ARGS="${RUN_ARGS} --capture-target-label ${CAPTURE_TARGET_LABEL}"
fi
if [ -n "${TARGET_AI_MODEL_PREFIX}" ]; then
    RUN_ARGS="${RUN_ARGS} --target-ai-model-prefix ${TARGET_AI_MODEL_PREFIX}"
fi
if [ -n "${CROP_BOTTOM_ROWS}" ]; then
    RUN_ARGS="${RUN_ARGS} --crop-bottom-rows ${CROP_BOTTOM_ROWS}"
fi
if [ "${NO_VIEWER}" = "1" ]; then
    RUN_ARGS="${RUN_ARGS} --no-viewer"
fi
if [ "${NO_CONTROL_THREAD}" = "1" ]; then
    RUN_ARGS="${RUN_ARGS} --no-control-thread"
fi
if [ "${NO_TARGET_DETECT}" = "1" ]; then
    RUN_ARGS="${RUN_ARGS} --no-target-detect"
fi

info_echo "项目名称: ${PROJ_NAME}"
info_echo "输出目录: ${OUT_DIR}"
info_echo "目标板IP: ${REMOTE_IP}"
info_echo "上位机IP: ${VIEWER_IP}"
info_echo "上位机UDP端口: ${VIEWER_PORT}"
info_echo "如网络变化，可直接修改 build.sh 顶部默认值，或用 --viewer-ip/--viewer-port 覆盖"
if [ -n "${RUN_ARGS}" ]; then
    info_echo "运行参数:${RUN_ARGS}"
fi

mkdir -p "${OUT_DIR}" || error_exit "无法创建 out 目录"

# 自动检测：如果 git HEAD 变了，说明代码版本已切换，必须清理旧 .o 避免链接错误。
GIT_HEAD_STAMP="${OUT_DIR}/.git_head_stamp"
CURRENT_GIT_HEAD="$(cd "${PROJ_DIR}" && git rev-parse HEAD 2>/dev/null || echo 'no-git')"
if [ "${CLEAN_BUILD}" = "1" ]; then
    info_echo "开始清理 out 目录"
    clean_out_dir
elif [ -f "${GIT_HEAD_STAMP}" ]; then
    STORED_HEAD="$(cat "${GIT_HEAD_STAMP}")"
    if [ "${STORED_HEAD}" != "${CURRENT_GIT_HEAD}" ]; then
        info_echo "检测到 git HEAD 变化（${STORED_HEAD:0:7} -> ${CURRENT_GIT_HEAD:0:7}），自动清理 out 目录"
        clean_out_dir
    fi
else
    info_echo "未找到 git HEAD 戳记，自动清理 out 目录以确保干净编译"
    clean_out_dir
fi

if [ -f "${OUT_DIR}/CMakeCache.txt" ]; then
    CACHE_SOURCE_DIR="$(read_cmake_cache_value "CMAKE_HOME_DIRECTORY")"
    CACHE_BUILD_DIR="$(sed -n 's/^# For build in directory: //p' "${OUT_DIR}/CMakeCache.txt" | head -n 1)"
    CACHE_C_COMPILER="$(read_cmake_cache_value "CMAKE_C_COMPILER")"
    CACHE_CXX_COMPILER="$(read_cmake_cache_value "CMAKE_CXX_COMPILER")"
    if [ -z "${CACHE_C_COMPILER}" ]; then
        CACHE_C_COMPILER="$(read_cmakefiles_compiler "C")"
    fi
    if [ -z "${CACHE_CXX_COMPILER}" ]; then
        CACHE_CXX_COMPILER="$(read_cmakefiles_compiler "CXX")"
    fi
    if [ "${CACHE_SOURCE_DIR}" != "${USER_DIR}" ] ||
       [ "${CACHE_BUILD_DIR}" != "${OUT_DIR}" ] ||
       [ "${CACHE_C_COMPILER}" != "${EXPECTED_C_COMPILER}" ] ||
       [ "${CACHE_CXX_COMPILER}" != "${EXPECTED_CXX_COMPILER}" ]; then
        info_echo "检测到 out/CMakeCache.txt 属于其他源码/输出目录或旧编译器配置，自动清理 out 目录"
        info_echo "缓存源码目录: ${CACHE_SOURCE_DIR:-未知}"
        info_echo "当前源码目录: ${USER_DIR}"
        info_echo "缓存C编译器: ${CACHE_C_COMPILER:-未知}"
        info_echo "当前C编译器: ${EXPECTED_C_COMPILER}"
        info_echo "缓存C++编译器: ${CACHE_CXX_COMPILER:-未知}"
        info_echo "当前C++编译器: ${EXPECTED_CXX_COMPILER}"
        clean_out_dir
    fi
fi

info_echo "执行 cmake 配置"
cmake -S "${USER_DIR}" -B "${OUT_DIR}" || error_exit "cmake 配置失败"

# 编译成功后记录当前 git HEAD，下次代码版本变化时自动清理。
echo "${CURRENT_GIT_HEAD}" > "${GIT_HEAD_STAMP}"

info_echo "开始 make -j${MAKE_JOBS}"
make -C "${OUT_DIR}" -j"${MAKE_JOBS}" || error_exit "make 编译失败"

[ -f "${TARGET_FILE}" ] || error_exit "未找到目标文件: ${TARGET_FILE}"
[ -d "${MODEL_DIR}" ] || error_exit "未找到模型目录: ${MODEL_DIR}"

info_echo "停止板端正在运行的 ${PROJ_NAME}，避免覆盖执行中文件失败"
ssh -o BatchMode=yes "${REMOTE_USER}@${REMOTE_IP}" \
    "killall '${PROJ_NAME}' >/dev/null 2>&1 || true" \
    || info_echo "未能通过 SSH 预停止旧进程，继续尝试上传"
sleep 1

info_echo "开始上传 ${TARGET_FILE} 到 ${REMOTE_USER}@${REMOTE_IP}:${REMOTE_PATH}"
scp -O "${TARGET_FILE}" "${REMOTE_USER}@${REMOTE_IP}:${REMOTE_PATH}" || error_exit "scp 上传失败"

info_echo "开始上传模型目录 ${MODEL_DIR} 到 ${REMOTE_USER}@${REMOTE_IP}:${REMOTE_PATH}"
scp -O -r "${MODEL_DIR}" "${REMOTE_USER}@${REMOTE_IP}:${REMOTE_PATH}" || error_exit "模型目录上传失败"

REMOTE_PATH_TRIMMED="${REMOTE_PATH%/}"
if [ -z "${REMOTE_PATH_TRIMMED}" ]; then
    REMOTE_PATH_TRIMMED="/"
fi
REMOTE_LOG_FILE="${REMOTE_PATH_TRIMMED}/${PROJ_NAME}.log"

if [ "${AUTO_RUN}" = "1" ]; then
    info_echo "上传完成，开始在板端后台启动 ${PROJ_NAME}"
    if ! ssh "${REMOTE_USER}@${REMOTE_IP}" \
        "cd '${REMOTE_PATH}' && chmod +x '${PROJ_NAME}' && nohup ./'${PROJ_NAME}' ${RUN_ARGS} > '${REMOTE_LOG_FILE}' 2>&1 < /dev/null &"; then
        error_exit "远程启动失败，请检查 SSH 连接、权限或板端依赖"
    fi
    info_echo "板端程序已后台启动，日志文件: ${REMOTE_LOG_FILE}"
    info_echo "查看实时日志命令: ssh ${REMOTE_USER}@${REMOTE_IP} \"tail -f '${REMOTE_LOG_FILE}'\""
else
    info_echo "上传完成，板端手动运行命令："
    echo "ssh ${REMOTE_USER}@${REMOTE_IP}"
    echo "cd ${REMOTE_PATH}"
    echo "chmod +x ${PROJ_NAME}"
    echo "./${PROJ_NAME}${RUN_ARGS}"
fi

exit 0
