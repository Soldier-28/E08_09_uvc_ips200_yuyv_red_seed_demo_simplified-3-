#!/usr/bin/env python3
"""Relay E08 viewer UDP packets on the Windows host.

Normal tuning topology:
  board -> Windows relay 192.168.5.18:19090
  relay -> Windows viewer 127.0.0.1:19091
  relay -> Ubuntu VM recorder 192.168.10.128:19100

Use separate receive/send sockets. Reusing the bound receive socket for cross
subnet sends can fail on Windows or introduce avoidable stalls.
"""

from __future__ import annotations

import argparse
import socket
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Relay LS2K E08 viewer UDP packets from Windows to viewer and VM recorder.")
    parser.add_argument("--listen-ip", default="192.168.5.18", help="Windows IP that receives board UDP. Default: 192.168.5.18")
    parser.add_argument("--listen-port", type=int, default=19090, help="Board-facing UDP port. Default: 19090")
    parser.add_argument("--viewer-ip", default="127.0.0.1", help="Local Windows viewer IP. Default: 127.0.0.1")
    parser.add_argument("--viewer-port", type=int, default=19091, help="Local Windows viewer UDP port. Default: 19091")
    parser.add_argument("--vm-ip", default="192.168.10.128", help="Ubuntu VM recorder IP. Default: 192.168.10.128")
    parser.add_argument("--vm-port", type=int, default=19100, help="Ubuntu VM recorder UDP port. Default: 19100")
    parser.add_argument("--recv-buffer", type=int, default=64 * 1024 * 1024, help="Requested receive buffer bytes.")
    parser.add_argument("--send-buffer", type=int, default=64 * 1024 * 1024, help="Requested send buffer bytes.")
    parser.add_argument("--stats-interval", type=float, default=1.0, help="Seconds between one-line stats. Default: 1.0")
    parser.add_argument("--no-viewer", action="store_true", help="Do not forward to the local Windows viewer.")
    parser.add_argument("--no-vm", action="store_true", help="Do not forward to the Ubuntu VM recorder.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    targets: list[tuple[str, int]] = []
    if not args.no_viewer:
        targets.append((args.viewer_ip, args.viewer_port))
    if not args.no_vm:
        targets.append((args.vm_ip, args.vm_port))
    if not targets:
        raise SystemExit("No relay targets enabled.")

    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, args.recv_buffer)
    send_sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, args.send_buffer)
    recv_sock.bind((args.listen_ip, args.listen_port))

    actual_recv = recv_sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
    actual_send = send_sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
    print(
        f"relay listening {args.listen_ip}:{args.listen_port}, "
        f"targets={targets}, SO_RCVBUF={actual_recv}, SO_SNDBUF={actual_send}",
        flush=True,
    )
    print("Run Windows viewer on UDP 19091 when relay owns 19090.", flush=True)

    packets = 0
    bytes_in = 0
    send_errors = 0
    started = time.monotonic()
    last_stats = started
    last_packets = 0
    last_bytes = 0

    while True:
        packet, addr = recv_sock.recvfrom(65535)
        packets += 1
        bytes_in += len(packet)
        for target in targets:
            try:
                send_sock.sendto(packet, target)
            except OSError as exc:
                send_errors += 1
                if send_errors <= 10 or send_errors % 100 == 0:
                    print(f"send error to {target}: {exc}", flush=True)

        now = time.monotonic()
        if now - last_stats >= args.stats_interval:
            dt = now - last_stats
            packet_rate = (packets - last_packets) / dt
            mb_rate = (bytes_in - last_bytes) / dt / 1024 / 1024
            print(
                f"packets={packets} rate={packet_rate:.0f}/s "
                f"throughput={mb_rate:.2f}MB/s from={addr} errors={send_errors}",
                flush=True,
            )
            last_stats = now
            last_packets = packets
            last_bytes = bytes_in


if __name__ == "__main__":
    raise SystemExit(main())
