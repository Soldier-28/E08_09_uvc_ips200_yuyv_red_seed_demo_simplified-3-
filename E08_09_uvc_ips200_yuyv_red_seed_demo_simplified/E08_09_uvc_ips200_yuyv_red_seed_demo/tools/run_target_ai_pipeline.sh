#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_PYTHON="${PROJECT_DIR}/.venv_target_ai/bin/python"

if [ ! -x "${VENV_PYTHON}" ]; then
    case "${1:-}" in
        status|-h|--help)
            FALLBACK_PYTHON="$(command -v python3 || true)"
            if [ -n "${FALLBACK_PYTHON}" ]; then
                exec "${FALLBACK_PYTHON}" "${SCRIPT_DIR}/target_ai_pipeline.py" "$@"
            fi
            ;;
    esac
    echo "[ERROR] 未找到虚拟环境: ${VENV_PYTHON}"
    echo "[INFO] 请先执行: bash ${SCRIPT_DIR}/setup_target_ai_env.sh"
    exit 1
fi

exec "${VENV_PYTHON}" "${SCRIPT_DIR}/target_ai_pipeline.py" "$@"
