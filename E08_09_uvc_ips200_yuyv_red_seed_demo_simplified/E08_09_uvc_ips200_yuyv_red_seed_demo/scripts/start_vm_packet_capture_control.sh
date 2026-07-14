#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RECORD_SCRIPT="${SCRIPT_DIR}/record_viewer_udp_packets.py"
OUTPUT_ROOT="/home/seekfree/LS2K0300_Library/LS2K300_Library/auto_saved_viewer_packets"
UNIT_NAME="e08-packet-capture-control"
HTTP_BIND="0.0.0.0"
HTTP_PORT="29100"
UDP_BIND="0.0.0.0"
UDP_PORT="19100"
PROJECT_NAME="E08_09_uvc_ips200_yuyv_red_seed_demo"

usage() {
    cat <<EOF
Usage: $0 [options]

Start the Ubuntu VM-side E08 packet capture control service for Windows viewer
remote recording.

Options:
  --http-bind <ip>      HTTP bind IP. Default: ${HTTP_BIND}
  --http-port <port>    HTTP control port. Default: ${HTTP_PORT}
  --bind-ip <ip>        UDP recorder bind IP. Default: ${UDP_BIND}
  --bind-port <port>    UDP recorder bind port. Default: ${UDP_PORT}
  --output-root <dir>   Capture output root. Default: ${OUTPUT_ROOT}
  --unit-name <name>    systemd user unit name. Default: ${UNIT_NAME}
  -h, --help            Show this help.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --http-bind)
            shift
            [ $# -gt 0 ] || { echo "--http-bind needs a value" >&2; exit 2; }
            HTTP_BIND="$1"
            ;;
        --http-port)
            shift
            [ $# -gt 0 ] || { echo "--http-port needs a value" >&2; exit 2; }
            HTTP_PORT="$1"
            ;;
        --bind-ip)
            shift
            [ $# -gt 0 ] || { echo "--bind-ip needs a value" >&2; exit 2; }
            UDP_BIND="$1"
            ;;
        --bind-port)
            shift
            [ $# -gt 0 ] || { echo "--bind-port needs a value" >&2; exit 2; }
            UDP_PORT="$1"
            ;;
        --output-root)
            shift
            [ $# -gt 0 ] || { echo "--output-root needs a value" >&2; exit 2; }
            OUTPUT_ROOT="$1"
            ;;
        --unit-name)
            shift
            [ $# -gt 0 ] || { echo "--unit-name needs a value" >&2; exit 2; }
            UNIT_NAME="$1"
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

[ -f "${RECORD_SCRIPT}" ] || { echo "Missing recorder script: ${RECORD_SCRIPT}" >&2; exit 1; }
mkdir -p "${OUTPUT_ROOT}"
LOG_FILE="${OUTPUT_ROOT}/control_server.log"

if command -v systemd-run >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1; then
    systemctl --user stop "${UNIT_NAME}.service" >/dev/null 2>&1 || true
    systemctl --user reset-failed "${UNIT_NAME}.service" >/dev/null 2>&1 || true
    systemd-run --user \
        --unit="${UNIT_NAME}" \
        --description="E08 VM packet capture control server" \
        --property="WorkingDirectory=${PROJECT_DIR}" \
        --property="StandardOutput=append:${LOG_FILE}" \
        --property="StandardError=append:${LOG_FILE}" \
        python3 "${RECORD_SCRIPT}" \
            --control-server \
            --http-bind "${HTTP_BIND}" \
            --http-port "${HTTP_PORT}" \
            --bind-ip "${UDP_BIND}" \
            --bind-port "${UDP_PORT}" \
            --output-root "${OUTPUT_ROOT}" \
            --project-name "${PROJECT_NAME}" \
            --control-ready-timeout 4 \
            --control-stop-timeout 4
else
    echo "systemd user manager is unavailable; falling back to nohup." >&2
    pkill -f "record_viewer_udp_packets.py --control-server .*--http-port ${HTTP_PORT}" >/dev/null 2>&1 || true
    nohup python3 "${RECORD_SCRIPT}" \
        --control-server \
        --http-bind "${HTTP_BIND}" \
        --http-port "${HTTP_PORT}" \
        --bind-ip "${UDP_BIND}" \
        --bind-port "${UDP_PORT}" \
        --output-root "${OUTPUT_ROOT}" \
        --project-name "${PROJECT_NAME}" \
        --control-ready-timeout 4 \
        --control-stop-timeout 4 \
        >> "${LOG_FILE}" 2>&1 < /dev/null &
fi

python3 - "${HTTP_PORT}" <<'PY'
import json
import sys
import time
from urllib.request import urlopen

port = sys.argv[1]
url = f"http://127.0.0.1:{port}/packet_capture/status"
last_error = ""
for _ in range(100):
    try:
        with urlopen(url, timeout=1.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        break
    except Exception as exc:
        last_error = str(exc)
        time.sleep(0.1)
else:
    print(f"Packet capture control did not answer at {url}: {last_error}", file=sys.stderr)
    sys.exit(1)
PY

echo "VM packet capture control URL: http://192.168.10.128:${HTTP_PORT}"
echo "Recorder UDP listen target   : ${UDP_BIND}:${UDP_PORT}"
echo "Log file                     : ${LOG_FILE}"
