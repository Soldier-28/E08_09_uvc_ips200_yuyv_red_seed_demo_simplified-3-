#!/usr/bin/env python3
"""Parse auto-saved E08 viewer UDP packet captures.

Input is either a capture directory created by record_viewer_udp_packets.py or
the packets.lsfvudp file inside it. Output is written to a parsed/ directory by
default and is intended for Codex/debug analysis.
"""

from __future__ import annotations

import argparse
import collections
import json
import struct
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator


REPO_ROOT = Path("/home/seekfree/LS2K0300_Library")
FAST_VIEWER_DIR = REPO_ROOT / "tools" / "fast_viewer"
if str(FAST_VIEWER_DIR) not in sys.path:
    sys.path.insert(0, str(FAST_VIEWER_DIR))

from ls2k_e08_03_viewer import (  # noqa: E402
    FORMAT_E08_META,
    FORMAT_E08_META_SYNC,
    FORMAT_GRAY8,
    FORMAT_MJPG,
    HEADER_STRUCT,
    MAGIC,
    merge_metadata_dict,
    parse_metadata_payload,
    parse_sync_metadata_payload,
)


CAPTURE_MAGIC = b"LSFVCAP1\n"
RECORD_HEADER = struct.Struct("<QHHI")
FORMAT_NAMES = {
    FORMAT_MJPG: "MJPG",
    FORMAT_E08_META: "META",
    FORMAT_GRAY8: "GRAY8",
    FORMAT_E08_META_SYNC: "META_SYNC",
}
STATE_KEYS = (
    "circle_type",
    "track_type",
    "cross_type",
    "target_state",
    "target_override_track_type",
    "circle_peak_preference_used",
    "circle_peak_preference_next",
    "circle_patch_active",
    "circle_patch_kind",
    "circle_patch_start_source",
    "circle_patch_target_idx",
    "circle_patch_steps",
    "tc264_white_peak_sample_count",
    "tc264_white_peak_accepted_count",
    "tc264_white_peak_selected_rank",
    "tc264_white_peak_fallback_to_global",
)
FLAG_STATE_KEYS = ("blind_patch_active", "Lpt0_found", "Lpt1_found", "far_lpt0_found", "far_lpt1_found")
OMIT_LARGE_META_KEYS = ("lab_mask_packed_b64", "roi_view_gray_b64", "roi_view_rgb_b64")


@dataclass
class PacketRecord:
    packet_index: int
    timestamp_ns: int
    peer_ip: str
    peer_port: int
    packet: bytes


class PartialFrame:
    def __init__(self, frame_id: int, frame_size: int, chunk_count: int, width: int, height: int, timestamp_ms: int):
        self.frame_id = frame_id
        self.frame_size = frame_size
        self.chunk_count = chunk_count
        self.width = width
        self.height = height
        self.timestamp_ms = timestamp_ms
        self.buffer = bytearray(frame_size)
        self.received: set[int] = set()
        self.received_bytes = 0
        self.first_packet_index = 0
        self.last_packet_index = 0
        self.first_arrival_ns = 0
        self.last_arrival_ns = 0

    def add_chunk(self, chunk_index: int, chunk_offset: int, payload: bytes, packet_index: int, arrival_ns: int) -> bool:
        if chunk_index in self.received:
            return False
        end_offset = chunk_offset + len(payload)
        if end_offset > self.frame_size:
            return False
        if not self.received:
            self.first_packet_index = packet_index
            self.first_arrival_ns = arrival_ns
        self.last_packet_index = packet_index
        self.last_arrival_ns = arrival_ns
        self.buffer[chunk_offset:end_offset] = payload
        self.received.add(chunk_index)
        self.received_bytes += len(payload)
        return (len(self.received) == self.chunk_count) and (self.received_bytes == self.frame_size)


def iso_from_ns(timestamp_ns: int) -> str:
    return datetime.fromtimestamp(timestamp_ns / 1_000_000_000).astimezone().isoformat(timespec="milliseconds")


def load_manifest(capture_dir: Path) -> dict[str, Any]:
    manifest_path = capture_dir / "manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def resolve_packet_file(input_path: Path) -> tuple[Path, Path]:
    path = input_path.expanduser().resolve()
    if path.is_dir():
        packet_file = path / "packets.lsfvudp"
        capture_dir = path
    else:
        packet_file = path
        capture_dir = path.parent
    if not packet_file.exists():
        raise FileNotFoundError(f"packet file not found: {packet_file}")
    return capture_dir, packet_file


def iter_packet_records(packet_file: Path) -> Iterator[PacketRecord]:
    with packet_file.open("rb") as fp:
        magic = fp.read(len(CAPTURE_MAGIC))
        if magic != CAPTURE_MAGIC:
            raise ValueError(f"{packet_file} is not an LSFVCAP1 packet capture")
        packet_index = 0
        while True:
            header = fp.read(RECORD_HEADER.size)
            if not header:
                return
            if len(header) != RECORD_HEADER.size:
                raise ValueError(f"truncated record header at packet index {packet_index + 1}")
            timestamp_ns, peer_ip_len, peer_port, packet_len = RECORD_HEADER.unpack(header)
            peer_ip_bytes = fp.read(peer_ip_len)
            packet = fp.read(packet_len)
            if len(peer_ip_bytes) != peer_ip_len or len(packet) != packet_len:
                raise ValueError(f"truncated record payload at packet index {packet_index + 1}")
            packet_index += 1
            yield PacketRecord(
                packet_index=packet_index,
                timestamp_ns=timestamp_ns,
                peer_ip=peer_ip_bytes.decode("utf-8", errors="replace"),
                peer_port=peer_port,
                packet=packet,
            )


def compact_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    compact = dict(meta)
    omitted: dict[str, int] = {}
    for key in OMIT_LARGE_META_KEYS:
        value = compact.get(key)
        if isinstance(value, str) and value:
            omitted[key] = len(value)
            compact[key] = ""
    if omitted:
        compact["_omitted_payload_lengths"] = omitted
    return compact


def write_jsonl(fp, obj: dict[str, Any]) -> None:
    fp.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")


def counter_to_dict(counter: collections.Counter) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items(), key=lambda item: str(item[0]))}


def bump_range(ranges: dict[str, dict[str, int]], format_name: str, frame_id: int) -> None:
    entry = ranges.setdefault(format_name, {"min": frame_id, "max": frame_id})
    entry["min"] = min(entry["min"], frame_id)
    entry["max"] = max(entry["max"], frame_id)


def write_pgm(path: Path, width: int, height: int, pixels: bytes) -> None:
    path.write_bytes(f"P5\n{width} {height}\n255\n".encode("ascii") + pixels)


def parse_capture(capture_dir: Path, packet_file: Path, output_dir: Path, *, compact_records: bool, limit_packets: int | None) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata_records.jsonl"
    frames_path = output_dir / "frames_index.jsonl"
    transitions_path = output_dir / "state_transitions.jsonl"
    latest_gray_path = output_dir / "latest_gray.pgm"

    partials: dict[int, PartialFrame] = {}
    latest_full_meta: dict[str, Any] = {}
    last_state: dict[str, Any] = {}
    latest_gray: tuple[int, int, int, bytes] | None = None

    datagrams_total = 0
    bytes_total = 0
    valid_viewer_packets = 0
    invalid_viewer_packets = 0
    malformed_viewer_packets = 0
    duplicate_chunks = 0
    dropped_incomplete = collections.Counter()
    completed = collections.Counter()
    peers = collections.Counter()
    frame_id_ranges: dict[str, dict[str, int]] = {}
    circle_type_counts = collections.Counter()
    track_type_counts = collections.Counter()
    cross_type_counts = collections.Counter()
    target_state_counts = collections.Counter()
    override_track_type_counts = collections.Counter()
    flag_true_counts = collections.Counter()
    transition_count = 0
    metadata_count = 0
    first_arrival_ns: int | None = None
    last_arrival_ns: int | None = None

    with metadata_path.open("w", encoding="utf-8") as metadata_fp, frames_path.open("w", encoding="utf-8") as frames_fp, transitions_path.open("w", encoding="utf-8") as transitions_fp:
        for record in iter_packet_records(packet_file):
            if limit_packets is not None and datagrams_total >= limit_packets:
                break

            datagrams_total += 1
            bytes_total += len(record.packet)
            peers[f"{record.peer_ip}:{record.peer_port}"] += 1
            first_arrival_ns = record.timestamp_ns if first_arrival_ns is None else min(first_arrival_ns, record.timestamp_ns)
            last_arrival_ns = record.timestamp_ns if last_arrival_ns is None else max(last_arrival_ns, record.timestamp_ns)

            if len(record.packet) < HEADER_STRUCT.size:
                invalid_viewer_packets += 1
                continue

            (
                magic,
                frame_id,
                frame_size,
                chunk_offset,
                chunk_size,
                chunk_index,
                chunk_count,
                width,
                height,
                frame_format,
                flags,
                timestamp_ms,
            ) = HEADER_STRUCT.unpack_from(record.packet, 0)

            if magic != MAGIC or frame_format not in FORMAT_NAMES:
                invalid_viewer_packets += 1
                continue

            valid_viewer_packets += 1
            payload = record.packet[HEADER_STRUCT.size:]
            if len(payload) != chunk_size or frame_size <= 0 or chunk_count <= 0:
                malformed_viewer_packets += 1
                continue

            format_name = FORMAT_NAMES[frame_format]
            current = partials.get(frame_format)
            if current is None:
                current = PartialFrame(frame_id, frame_size, chunk_count, width, height, timestamp_ms)
                partials[frame_format] = current
            elif frame_id < current.frame_id:
                dropped_incomplete[format_name] += 1
                continue
            elif frame_id != current.frame_id:
                dropped_incomplete[format_name] += 1
                current = PartialFrame(frame_id, frame_size, chunk_count, width, height, timestamp_ms)
                partials[frame_format] = current

            if (
                current.frame_size != frame_size
                or current.chunk_count != chunk_count
                or current.width != width
                or current.height != height
            ):
                dropped_incomplete[format_name] += 1
                current = PartialFrame(frame_id, frame_size, chunk_count, width, height, timestamp_ms)
                partials[frame_format] = current

            chunks_before = len(current.received)
            frame_complete = current.add_chunk(chunk_index, chunk_offset, payload, record.packet_index, record.timestamp_ns)
            if len(current.received) == chunks_before:
                duplicate_chunks += 1
                continue

            if not frame_complete:
                continue

            frame_payload = bytes(current.buffer)
            completed[format_name] += 1
            bump_range(frame_id_ranges, format_name, current.frame_id)
            frame_record = {
                "format": format_name,
                "frame_id": current.frame_id,
                "width": current.width,
                "height": current.height,
                "timestamp_ms": current.timestamp_ms,
                "frame_size": current.frame_size,
                "chunk_count": current.chunk_count,
                "first_packet_index": current.first_packet_index,
                "last_packet_index": current.last_packet_index,
                "first_arrival_ns": current.first_arrival_ns,
                "last_arrival_ns": current.last_arrival_ns,
                "first_arrival": iso_from_ns(current.first_arrival_ns) if current.first_arrival_ns else "",
                "last_arrival": iso_from_ns(current.last_arrival_ns) if current.last_arrival_ns else "",
                "header_flags": flags,
            }
            write_jsonl(frames_fp, frame_record)

            if frame_format == FORMAT_GRAY8:
                if current.width > 0 and current.height > 0 and current.width * current.height == len(frame_payload):
                    latest_gray = (current.frame_id, current.width, current.height, frame_payload)
            elif frame_format in (FORMAT_E08_META, FORMAT_E08_META_SYNC):
                try:
                    if frame_format == FORMAT_E08_META:
                        meta = parse_metadata_payload(frame_payload)
                    else:
                        sync_meta = parse_sync_metadata_payload(frame_payload)
                        meta = merge_metadata_dict(latest_full_meta, sync_meta) if sync_meta is not None else None
                except Exception:
                    meta = None

                if meta is not None:
                    if frame_format == FORMAT_E08_META:
                        latest_full_meta = dict(meta)
                    metadata_count += 1
                    circle_type_counts[meta.get("circle_type")] += 1
                    track_type_counts[meta.get("track_type")] += 1
                    cross_type_counts[meta.get("cross_type")] += 1
                    target_state_counts[meta.get("target_state")] += 1
                    override_track_type_counts[meta.get("target_override_track_type")] += 1
                    for flag_key, flag_value in (meta.get("flags") or {}).items():
                        if flag_value:
                            flag_true_counts[flag_key] += 1

                    meta_record = {
                        "packet_index": record.packet_index,
                        "format": format_name,
                        "arrival_ns": record.timestamp_ns,
                        "arrival": iso_from_ns(record.timestamp_ns),
                        "frame_id": meta.get("frame_id", current.frame_id),
                        "timestamp_ms": current.timestamp_ms,
                        "metadata": compact_metadata(meta) if compact_records else meta,
                    }
                    write_jsonl(metadata_fp, meta_record)

                    next_state: dict[str, Any] = {}
                    for key in STATE_KEYS:
                        next_state[key] = meta.get(key)
                    flags_dict = meta.get("flags") or {}
                    for key in FLAG_STATE_KEYS:
                        next_state[f"flags.{key}"] = flags_dict.get(key)
                    if last_state and next_state != last_state:
                        changes = {
                            key: {"from": last_state.get(key), "to": next_state.get(key)}
                            for key in next_state
                            if last_state.get(key) != next_state.get(key)
                        }
                        if changes:
                            transition_count += 1
                            write_jsonl(
                                transitions_fp,
                                {
                                    "frame_id": meta.get("frame_id", current.frame_id),
                                    "arrival_ns": record.timestamp_ns,
                                    "arrival": iso_from_ns(record.timestamp_ns),
                                    "changes": changes,
                                },
                            )
                    last_state = next_state

            partials.pop(frame_format, None)

    latest_gray_info: dict[str, Any] | None = None
    if latest_gray is not None:
        frame_id, width, height, pixels = latest_gray
        write_pgm(latest_gray_path, width, height, pixels)
        latest_gray_info = {
            "frame_id": frame_id,
            "width": width,
            "height": height,
            "path": str(latest_gray_path),
        }

    partial_left = {
        FORMAT_NAMES.get(fmt, str(fmt)): {
            "frame_id": partial.frame_id,
            "received_chunks": len(partial.received),
            "chunk_count": partial.chunk_count,
            "received_bytes": partial.received_bytes,
            "frame_size": partial.frame_size,
        }
        for fmt, partial in partials.items()
        if partial.received
    }

    summary = {
        "capture_dir": str(capture_dir),
        "packet_file": str(packet_file),
        "manifest": load_manifest(capture_dir),
        "output_dir": str(output_dir),
        "datagrams_total": datagrams_total,
        "bytes_total": bytes_total,
        "valid_viewer_packets": valid_viewer_packets,
        "invalid_viewer_packets": invalid_viewer_packets,
        "malformed_viewer_packets": malformed_viewer_packets,
        "duplicate_chunks": duplicate_chunks,
        "completed_by_format": counter_to_dict(completed),
        "dropped_incomplete_by_format": counter_to_dict(dropped_incomplete),
        "partial_frames_left": partial_left,
        "metadata_records": metadata_count,
        "state_transitions": transition_count,
        "frame_id_ranges": frame_id_ranges,
        "peers": counter_to_dict(peers),
        "first_arrival_ns": first_arrival_ns,
        "last_arrival_ns": last_arrival_ns,
        "first_arrival": iso_from_ns(first_arrival_ns) if first_arrival_ns else "",
        "last_arrival": iso_from_ns(last_arrival_ns) if last_arrival_ns else "",
        "circle_type_counts": counter_to_dict(circle_type_counts),
        "track_type_counts": counter_to_dict(track_type_counts),
        "cross_type_counts": counter_to_dict(cross_type_counts),
        "target_state_counts": counter_to_dict(target_state_counts),
        "target_override_track_type_counts": counter_to_dict(override_track_type_counts),
        "flag_true_counts": counter_to_dict(flag_true_counts),
        "latest_gray": latest_gray_info,
        "artifacts": {
            "summary": str(output_dir / "summary.json"),
            "metadata_records": str(metadata_path),
            "frames_index": str(frames_path),
            "state_transitions": str(transitions_path),
            "latest_gray": str(latest_gray_path) if latest_gray_info else "",
        },
        "notes": [
            "metadata_records.jsonl omits large base64 image payload strings by default; the raw packets remain complete.",
            "Use --full-metadata-records if the parsed JSONL must keep those payload strings too.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse an auto-saved E08 viewer UDP packet capture.")
    parser.add_argument("capture", type=Path, help="Capture directory or packets.lsfvudp file.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory. Default: <capture>/parsed")
    parser.add_argument("--full-metadata-records", action="store_true", help="Keep large base64 payload fields in metadata_records.jsonl.")
    parser.add_argument("--limit-packets", type=int, default=None, help="Only parse the first N stored UDP datagrams.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    capture_dir, packet_file = resolve_packet_file(args.capture)
    output_dir = args.output_dir.expanduser().resolve() if args.output_dir is not None else capture_dir / "parsed"
    summary = parse_capture(
        capture_dir,
        packet_file,
        output_dir,
        compact_records=not args.full_metadata_records,
        limit_packets=args.limit_packets,
    )
    print(json.dumps({
        "summary": summary["artifacts"]["summary"],
        "metadata_records": summary["artifacts"]["metadata_records"],
        "frames_index": summary["artifacts"]["frames_index"],
        "state_transitions": summary["artifacts"]["state_transitions"],
        "datagrams_total": summary["datagrams_total"],
        "metadata_records_count": summary["metadata_records"],
        "completed_by_format": summary["completed_by_format"],
        "latest_gray": summary["latest_gray"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
