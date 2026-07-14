#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${PROJECT_DIR}/.venv_target_ai"
REQ_FILE="${SCRIPT_DIR}/requirements-target-ai.txt"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "[ERROR] 未找到 ${PYTHON_BIN}，请先安装 Python 3.10+"
    exit 1
fi

PYTHON_VERSION="$("${PYTHON_BIN}" - <<'PY'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}")
PY
)"

create_virtualenv() {
    if "${PYTHON_BIN}" -m venv "${VENV_DIR}"; then
        echo "[INFO] 已使用 python -m venv 创建虚拟环境"
        return 0
    fi

    echo "[WARN] python -m venv 创建失败，尝试使用 virtualenv 兜底"

    if command -v virtualenv >/dev/null 2>&1; then
        virtualenv -p "${PYTHON_BIN}" "${VENV_DIR}"
        echo "[INFO] 已使用 virtualenv 创建虚拟环境"
        return 0
    fi

    echo "[ERROR] 当前系统缺少 venv/ensurepip，且未安装 virtualenv。"
    echo "[INFO] Debian/Ubuntu 可先执行：sudo apt install python${PYTHON_VERSION}-venv"
    echo "[INFO] 或先执行：${PYTHON_BIN} -m pip install --user virtualenv"
    exit 1
}

echo "[INFO] 使用 Python: ${PYTHON_BIN}"
echo "[INFO] 虚拟环境目录: ${VENV_DIR}"

rm -rf "${VENV_DIR}"
create_virtualenv
"${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel
"${VENV_DIR}/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
"${VENV_DIR}/bin/python" -m pip install -r "${REQ_FILE}"

echo "[INFO] 环境安装完成"
echo "[INFO] 运行方式:"
echo "  ${PROJECT_DIR}/.venv_target_ai/bin/python ${SCRIPT_DIR}/target_ai_pipeline.py --help"
