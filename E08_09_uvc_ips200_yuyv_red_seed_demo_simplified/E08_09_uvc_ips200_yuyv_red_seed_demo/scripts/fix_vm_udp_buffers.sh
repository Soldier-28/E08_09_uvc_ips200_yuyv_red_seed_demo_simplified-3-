#!/bin/bash
set -euo pipefail

CONF_FILE="/etc/sysctl.d/99-e08-viewer-udp.conf"

cat <<'MSG'
This raises the Ubuntu VM UDP socket buffers for E08 viewer packet capture.
It requires sudo because Linux currently caps SO_RCVBUF too low for this stream.
MSG

sudo sysctl -w \
  net.core.rmem_max=67108864 \
  net.core.rmem_default=67108864 \
  net.core.wmem_max=67108864 \
  net.core.wmem_default=67108864

tmp_file="$(mktemp)"
cat > "${tmp_file}" <<'EOF'
net.core.rmem_max=67108864
net.core.rmem_default=67108864
net.core.wmem_max=67108864
net.core.wmem_default=67108864
EOF

sudo install -m 0644 "${tmp_file}" "${CONF_FILE}"
rm -f "${tmp_file}"

echo "Installed ${CONF_FILE}"
sysctl net.core.rmem_max net.core.rmem_default net.core.wmem_max net.core.wmem_default
