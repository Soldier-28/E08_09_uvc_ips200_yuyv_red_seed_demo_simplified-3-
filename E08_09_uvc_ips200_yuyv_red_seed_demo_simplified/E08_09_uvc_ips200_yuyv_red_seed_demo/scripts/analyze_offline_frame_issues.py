#!/usr/bin/env python3
"""Generate offline diagnostics for selected E08 viewer frames.

This script reads an auto-saved viewer packet capture, reconstructs selected
GRAY8 frames, loads parsed metadata, and produces visual explanations for:

* frame 1223: right-out circle far-line seed jump after corner loss
* frame 1434: near-corner detection and parameter sensitivity
* frame 3103: top-edge farline being consumed as a right boundary in IPM
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path("/home/seekfree/LS2K0300_Library")
FAST_VIEWER_DIR = REPO_ROOT / "tools" / "fast_viewer"
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
if str(FAST_VIEWER_DIR) not in sys.path:
    sys.path.insert(0, str(FAST_VIEWER_DIR))

from ls2k_e08_03_viewer import FORMAT_GRAY8, HEADER_STRUCT, MAGIC  # noqa: E402
from parse_saved_viewer_packets import PartialFrame, iter_packet_records  # noqa: E402


CAPTURE_DEFAULT = (
    REPO_ROOT
    / "LS2K300_Library"
    / "auto_saved_viewer_packets"
    / "capture_000061_20260504_010346"
)

MAX_POINTS = 160
IMAGE_W = 320
IMAGE_H = 175
SAMPLE_DIST = 0.02
PIXEL_PER_METER = 55.0
SAMPLE_PIXEL_DIST = SAMPLE_DIST * PIXEL_PER_METER
CENTER_SHIFT_PX = 12.5
CENTER_STEP = 5

ROT = (
    (-7.286756, -0.000000, 280.942761),
    (-6.105499, -0.939955, 309.452862),
    (-0.038159, -0.000000, 1.000000),
)
INV_ROT = (
    (-0.137235, -0.000000, 38.555256),
    (-0.832653, 0.501348, 78.784367),
    (-0.005237, -0.000000, 1.000000),
)

CIRCLE_NAMES = {
    0: "CIRCLE_NONE",
    1: "CIRCLE_LEFT_BEGIN",
    2: "CIRCLE_RIGHT_BEGIN",
    3: "CIRCLE_LEFT_IN",
    4: "CIRCLE_RIGHT_IN",
    5: "CIRCLE_LEFT_RUNNING",
    6: "CIRCLE_RIGHT_RUNNING",
    7: "CIRCLE_LEFT_OUT",
    8: "CIRCLE_RIGHT_OUT",
    9: "CIRCLE_LEFT_END",
    10: "CIRCLE_RIGHT_END",
}
CROSS_NAMES = {
    0: "CROSS_NONE",
    4: "CROSS_HALF_LEFT",
    5: "CROSS_HALF_RIGHT",
}
PATCH_SOURCE_NAMES = {
    0: "none",
    1: "left_bird",
    2: "left_raw",
    3: "history",
    4: "fallback",
    5: "corner",
    6: "near_line",
    7: "legacy",
    8: "raw_left",
    9: "far_line",
}
PATCH_KIND_NAMES = {
    0: "none",
    1: "left_in patches right",
    2: "left_out patches right",
    3: "right_in patches left",
    4: "right_out patches left",
}

COLORS = {
    "left": (83, 255, 134),
    "right": (83, 255, 134),
    "far_left": (255, 216, 70),
    "far_right": (74, 166, 255),
    "mid": (92, 225, 255),
    "red": (255, 78, 78),
    "yellow": (255, 230, 60),
    "blue": (80, 170, 255),
    "white": (245, 248, 255),
    "orange": (255, 150, 70),
    "magenta": (255, 58, 220),
    "green": (78, 255, 132),
    "dim": (120, 140, 150),
}


def clamp(value: int, low: int, high: int) -> int:
    return high if value > high else low if value < low else value


def as_point(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    x, y = value[0], value[1]
    if x is None or y is None:
        return None
    if float(x) < 0 or float(y) < 0:
        return None
    return float(x), float(y)


def as_points(value: Any) -> list[tuple[float, float]]:
    if not isinstance(value, list):
        return []
    out: list[tuple[float, float]] = []
    for item in value:
        point = as_point(item)
        if point is not None:
            out.append(point)
    return out


def cal_rot(point: tuple[float, float]) -> tuple[float, float]:
    x, y = point
    d = ROT[2][0] * y + ROT[2][1] * x + ROT[2][2]
    if abs(d) < 1e-4:
        d = 1e-4 if d >= 0 else -1e-4
    bx = (ROT[1][0] * y + ROT[1][1] * x + ROT[1][2]) / d
    by = (ROT[0][0] * y + ROT[0][1] * x + ROT[0][2]) / d
    return bx, by


def cal_inv_rot(point: tuple[float, float]) -> tuple[float, float]:
    x, y = point
    d = INV_ROT[2][0] * y + INV_ROT[2][1] * x + 1.0
    if abs(d) < 1e-4:
        d = 1e-4 if d >= 0 else -1e-4
    rx = (INV_ROT[1][0] * y + INV_ROT[1][1] * x + INV_ROT[1][2]) / d
    ry = (INV_ROT[0][0] * y + INV_ROT[0][1] * x + INV_ROT[0][2]) / d
    return rx, ry


def gray_lookup(gray: Image.Image, x: float, y: float) -> int:
    ix = clamp(int(round(x)), 0, gray.width - 1)
    iy = clamp(int(round(y)), 0, gray.height - 1)
    return int(gray.getpixel((ix, iy)))


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    ):
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


FONT_10 = load_font(10)
FONT_12 = load_font(12)
FONT_14 = load_font(14)
FONT_16 = load_font(16)


def draw_text_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    lines: Iterable[str],
    font: ImageFont.ImageFont = FONT_12,
    fill: tuple[int, int, int] = COLORS["white"],
    bg: tuple[int, int, int] = (0, 0, 0),
) -> None:
    lines = list(lines)
    if not lines:
        return
    x, y = xy
    widths: list[int] = []
    heights: list[int] = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        widths.append(bbox[2] - bbox[0])
        heights.append(bbox[3] - bbox[1])
    box_w = max(widths) + 12
    line_h = max(14, max(heights) + 4)
    box_h = line_h * len(lines) + 8
    draw.rectangle((x, y, x + box_w, y + box_h), fill=bg, outline=(55, 65, 70))
    cy = y + 5
    for line in lines:
        draw.text((x + 6, cy), line, fill=fill, font=font)
        cy += line_h


def draw_dot(
    draw: ImageDraw.ImageDraw,
    point: tuple[float, float] | None,
    color: tuple[int, int, int],
    radius: int = 4,
    outline: tuple[int, int, int] | None = (0, 0, 0),
) -> None:
    if point is None:
        return
    x, y = point
    if not (-50 <= x <= IMAGE_W + 50 and -50 <= y <= IMAGE_H + 50):
        return
    box = (int(x - radius), int(y - radius), int(x + radius), int(y + radius))
    draw.ellipse(box, fill=color, outline=outline)


def draw_cross(
    draw: ImageDraw.ImageDraw,
    point: tuple[float, float] | None,
    color: tuple[int, int, int],
    radius: int = 6,
) -> None:
    if point is None:
        return
    x, y = point
    draw.line((x - radius, y, x + radius, y), fill=color, width=2)
    draw.line((x, y - radius, x, y + radius), fill=color, width=2)


def draw_poly(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[float, float]],
    color: tuple[int, int, int],
    width: int = 2,
    radius: int = 1,
) -> None:
    if len(points) >= 2:
        draw.line([(float(x), float(y)) for x, y in points], fill=color, width=width)
    elif len(points) == 1:
        draw_dot(draw, points[0], color, radius=radius)
    if radius > 0:
        for point in points[:: max(1, len(points) // 80)]:
            draw_dot(draw, point, color, radius=radius, outline=None)


def arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    color: tuple[int, int, int],
    width: int = 2,
) -> None:
    draw.line((start[0], start[1], end[0], end[1]), fill=color, width=width)
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return
    ux = dx / length
    uy = dy / length
    left = (-uy, ux)
    size = 7
    p1 = (end[0] - ux * size + left[0] * size * 0.55, end[1] - uy * size + left[1] * size * 0.55)
    p2 = (end[0] - ux * size - left[0] * size * 0.55, end[1] - uy * size - left[1] * size * 0.55)
    draw.polygon((end, p1, p2), fill=color)


def blur_points(points: list[tuple[float, float]], kernel: int = 7) -> list[tuple[float, float]]:
    if not points:
        return []
    half = kernel // 2
    denom = float((half + 1) * (half + 1))
    out: list[tuple[float, float]] = []
    for index in range(len(points)):
        sx = 0.0
        sy = 0.0
        for delta in range(-half, half + 1):
            weight = float(half + 1 - abs(delta))
            src = points[clamp(index + delta, 0, len(points) - 1)]
            sx += src[0] * weight
            sy += src[1] * weight
        out.append((sx / denom, sy / denom))
    return out


def resample_points(
    points: list[tuple[float, float]],
    dist: float = SAMPLE_PIXEL_DIST,
    max_points: int = MAX_POINTS,
) -> list[tuple[float, float]]:
    if not points:
        return []
    out = [points[0]]
    dist_acc = 0.0
    dist_next = dist
    for index in range(len(points) - 1):
        x0, y0 = points[index]
        x1, y1 = points[index + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 1e-4:
            continue
        while dist_acc + seg_len >= dist_next:
            t = (dist_next - dist_acc) / seg_len
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
            dist_next += dist
            if len(out) >= max_points:
                return out
        dist_acc += seg_len
    return out


def local_angles(points: list[tuple[float, float]], dist_pts: int) -> list[float]:
    out = [0.0] * MAX_POINTS
    if len(points) < 2 * dist_pts + 1:
        return out
    for index in range(len(points)):
        if index < dist_pts or index >= len(points) - dist_pts:
            continue
        dx1 = points[index][0] - points[index - dist_pts][0]
        dy1 = points[index][1] - points[index - dist_pts][1]
        dx2 = points[index + dist_pts][0] - points[index][0]
        dy2 = points[index + dist_pts][1] - points[index][1]
        angle = math.atan2(dy2, dx2) - math.atan2(dy1, dx1)
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        out[index] = angle
    return out


def nms_angle(angles: list[float], num: int, kernel: int) -> list[float]:
    out = angles[:]
    half = kernel // 2
    for index in range(num):
        for delta in range(-half, half + 1):
            other = index + delta
            if other < 0 or other >= num:
                continue
            if abs(angles[other]) > abs(out[index]):
                out[index] = 0.0
                break
    return out


@dataclass
class CornerParams:
    label: str = "baseline"
    angle_dist: float = 0.10
    nms_kernel: int = 5
    left_base_deg: float = 70.0
    left_decay_deg: float = 0.60
    left_min_deg: float = 50.0
    right_base_deg: float = 68.0
    right_decay_deg: float = 0.30
    right_min_deg: float = 48.0
    right_xdiff_min: float = 2.0
    max_angle_deg: float = 135.0
    max_index: int = 65


@dataclass
class CornerCandidate:
    index: int
    raw_angle_deg: float
    conf_deg: float
    threshold_deg: float
    xdiff: float
    ydiff: float
    accepted: bool
    reason: str


@dataclass
class CornerAnalysis:
    raw: list[tuple[float, float]]
    ipm: list[tuple[float, float]]
    blurred: list[tuple[float, float]]
    sampled: list[tuple[float, float]]
    angle_raw: list[float]
    angle_nms: list[float]
    candidates: list[CornerCandidate]
    selected_index: int | None
    selected_raw: tuple[float, float] | None
    selected_ipm: tuple[float, float] | None


def point_to_raw(point: tuple[float, float] | None) -> tuple[float, float] | None:
    if point is None:
        return None
    return cal_inv_rot(point)


def analyze_corner_line(
    raw_points: list[tuple[float, float]],
    side: str,
    params: CornerParams,
) -> CornerAnalysis:
    ipm = [cal_rot(point) for point in raw_points]
    blurred = blur_points(ipm, 7)
    sampled = resample_points(blurred, SAMPLE_PIXEL_DIST, MAX_POINTS)
    k_step = int(round(params.angle_dist / SAMPLE_DIST))
    if k_step < 1:
        k_step = 1
    angle_raw = local_angles(sampled, k_step)
    angle_nms = nms_angle(angle_raw, len(sampled), params.nms_kernel)
    candidates: list[CornerCandidate] = []
    selected: int | None = None
    best_right: tuple[int, float] | None = None

    for index in range(min(len(sampled), 70)):
        if angle_nms[index] == 0.0:
            continue
        im1 = clamp(index - k_step, 0, len(sampled) - 1)
        ip1 = clamp(index + k_step, 0, len(sampled) - 1)
        conf = abs(angle_nms[index]) - (abs(angle_raw[im1]) + abs(angle_raw[ip1])) / 2.0
        conf_deg = conf * 180.0 / math.pi
        raw_angle_deg = angle_nms[index] * 180.0 / math.pi
        x_close = sampled[im1][0]
        x_far = sampled[ip1][0]
        y_close = sampled[im1][1]
        y_far = sampled[ip1][1]
        xdiff = x_far - x_close
        ydiff = y_close - y_far
        if side == "left":
            threshold = max(params.left_min_deg, params.left_base_deg - params.left_decay_deg * index)
            geometry = y_close > y_far
        else:
            threshold = max(params.right_min_deg, params.right_base_deg - params.right_decay_deg * index)
            geometry = (y_close > y_far) and ((x_far - x_close) > params.right_xdiff_min)
        accepted = (
            conf_deg > threshold
            and conf_deg < params.max_angle_deg
            and index < params.max_index
            and geometry
        )
        reason = "accept"
        if not geometry:
            reason = "geo"
        elif conf_deg <= threshold:
            reason = "low"
        elif conf_deg >= params.max_angle_deg:
            reason = "too_big"
        elif index >= params.max_index:
            reason = "far"
        candidates.append(
            CornerCandidate(
                index=index,
                raw_angle_deg=raw_angle_deg,
                conf_deg=conf_deg,
                threshold_deg=threshold,
                xdiff=xdiff,
                ydiff=ydiff,
                accepted=accepted,
                reason=reason,
            )
        )
        if accepted:
            if side == "left":
                selected = index
                break
            if best_right is None or conf_deg > best_right[1]:
                best_right = (index, conf_deg)

    if side == "right" and best_right is not None:
        selected = best_right[0]

    selected_ipm = sampled[selected] if selected is not None and selected < len(sampled) else None
    selected_raw = point_to_raw(selected_ipm) if selected_ipm is not None else None
    return CornerAnalysis(
        raw=raw_points,
        ipm=ipm,
        blurred=blurred,
        sampled=sampled,
        angle_raw=angle_raw,
        angle_nms=angle_nms,
        candidates=candidates,
        selected_index=selected,
        selected_raw=selected_raw,
        selected_ipm=selected_ipm,
    )


def sanitize_monotonic(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(points) <= 1:
        return points
    out = [points[0]]
    for point in points[1:]:
        if point[1] <= out[-1][1] + 0.5:
            out.append(point)
    return out


def smooth_path(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(points) <= 2:
        return points
    out = [points[0]]
    for prev_point, point, next_point in zip(points, points[1:], points[2:]):
        out.append(
            (
                (prev_point[0] + point[0] * 2.0 + next_point[0]) * 0.25,
                (prev_point[1] + point[1] * 2.0 + next_point[1]) * 0.25,
            )
        )
    out.append(points[-1])
    return out


def align_single_shifted_bottom(
    points: list[tuple[float, float]],
    reference_y: float,
) -> list[tuple[float, float]]:
    if len(points) <= 1:
        return points
    best_index = 0
    first_diff = abs(points[0][1] - reference_y)
    best_diff = first_diff
    for index, point in enumerate(points[1:], start=1):
        diff = abs(point[1] - reference_y)
        if diff < best_diff:
            best_diff = diff
            best_index = index
    if best_index <= 0 or (first_diff - best_diff) < 1.0 or (len(points) - best_index) < 3:
        return points
    return points[best_index:]


def shift_line_to_center(
    line: list[tuple[float, float]],
    side: str,
    keep_nonmonotonic: bool = False,
) -> list[tuple[float, float]]:
    if len(line) <= 2:
        return []
    shifted: list[tuple[float, float]] = []
    for index, point in enumerate(line):
        c_step = min(CENTER_STEP, index, len(line) - 1 - index)
        prev_index = index - c_step
        next_index = index + c_step
        if prev_index == next_index:
            prev_index = index - 1 if index > 0 else 0
            next_index = index + 1 if index < len(line) - 1 else len(line) - 1
        dx = line[next_index][0] - line[prev_index][0]
        dy = line[next_index][1] - line[prev_index][1]
        if side == "right":
            nx, ny = dy, -dx
            fallback = (-1.0, 0.0)
        else:
            nx, ny = -dy, dx
            fallback = (1.0, 0.0)
        length = math.hypot(nx, ny)
        if length > 1e-3:
            nx /= length
            ny /= length
        else:
            nx, ny = fallback
        shifted.append((point[0] + nx * CENTER_SHIFT_PX, point[1] + ny * CENTER_SHIFT_PX))
    shifted = align_single_shifted_bottom(shifted, line[0][1])
    if not keep_nonmonotonic:
        shifted = sanitize_monotonic(shifted)
    shifted = smooth_path(shifted)
    return resample_points(shifted, SAMPLE_PIXEL_DIST, MAX_POINTS)


def load_metadata(output_dir: Path) -> dict[int, dict[str, Any]]:
    metadata_path = output_dir / "metadata_records.jsonl"
    records: dict[int, dict[str, Any]] = {}
    with metadata_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            rec = json.loads(line)
            meta = rec["metadata"]
            records[int(meta["frame_id"])] = meta
    return records


def reconstruct_gray_frames(packet_file: Path, frame_ids: set[int]) -> dict[int, tuple[int, int, bytes]]:
    partials: dict[int, PartialFrame] = {}
    frames: dict[int, tuple[int, int, bytes]] = {}
    for record in iter_packet_records(packet_file):
        if len(record.packet) < HEADER_STRUCT.size:
            continue
        (
            magic,
            frame_id,
            frame_size,
            chunk_offset,
            _chunk_size,
            chunk_index,
            chunk_count,
            width,
            height,
            frame_format,
            _flags,
            timestamp_ms,
        ) = HEADER_STRUCT.unpack_from(record.packet, 0)
        if magic != MAGIC or frame_format != FORMAT_GRAY8 or frame_id not in frame_ids:
            continue
        partial = partials.get(frame_id)
        if partial is None:
            partial = PartialFrame(frame_id, frame_size, chunk_count, width, height, timestamp_ms)
            partials[frame_id] = partial
        payload = record.packet[HEADER_STRUCT.size:]
        complete = partial.add_chunk(chunk_index, chunk_offset, payload, record.packet_index, record.timestamp_ns)
        if complete:
            frames[frame_id] = (partial.width, partial.height, bytes(partial.buffer))
            if frame_ids.issubset(frames.keys()):
                break
    missing = sorted(frame_ids.difference(frames.keys()))
    if missing:
        print(f"warning: missing gray frames: {missing}", file=sys.stderr)
    return frames


def frame_to_image(frame: tuple[int, int, bytes]) -> Image.Image:
    width, height, pixels = frame
    return Image.frombytes("L", (width, height), pixels).convert("RGB")


def draw_raw_overlay(
    image: Image.Image,
    meta: dict[str, Any],
    title: str,
    extra_lines: Iterable[str] = (),
) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    draw_poly(draw, as_points(meta.get("raw_left")), COLORS["left"], width=2)
    draw_poly(draw, as_points(meta.get("raw_right")), COLORS["right"], width=2)
    draw_poly(draw, as_points(meta.get("far_left")), COLORS["far_left"], width=2)
    draw_poly(draw, as_points(meta.get("far_right")), COLORS["far_right"], width=2)
    draw_poly(draw, [point_to_raw(p) for p in as_points(meta.get("bird_mid")) if point_to_raw(p)], COLORS["mid"], width=2)
    lw = as_point(meta.get("longest_white_point"))
    lwt = as_point(meta.get("longest_white_top_point"))
    if lw and lwt:
        draw.line((lw[0], lw[1], lwt[0], lwt[1]), fill=COLORS["red"], width=1)
        draw_dot(draw, lw, COLORS["red"], radius=4)
        draw_dot(draw, lwt, COLORS["yellow"], radius=4)
    draw_dot(draw, as_point(meta.get("start0")), COLORS["yellow"], radius=5)
    draw_dot(draw, as_point(meta.get("start1")), COLORS["blue"], radius=5)
    draw_dot(draw, as_point(meta.get("left_search_start")), COLORS["orange"], radius=4)
    draw_dot(draw, as_point(meta.get("right_search_start")), COLORS["blue"], radius=4)
    draw_cross(draw, as_point(meta.get("lpt0_raw")), COLORS["red"], radius=6)
    draw_cross(draw, as_point(meta.get("lpt1_raw")), COLORS["red"], radius=6)
    draw_cross(draw, as_point(meta.get("far_lpt0_raw")), COLORS["green"], radius=6)
    draw_cross(draw, as_point(meta.get("far_lpt1_raw")), COLORS["green"], radius=6)
    patch_start = point_to_raw(as_point(meta.get("circle_patch_start")))
    patch_end = point_to_raw(as_point(meta.get("circle_patch_end")))
    patch_ctrl = point_to_raw(as_point(meta.get("circle_patch_control")))
    if patch_start and patch_end:
        if patch_ctrl:
            draw.line((patch_start[0], patch_start[1], patch_ctrl[0], patch_ctrl[1]), fill=(255, 255, 255), width=1)
            draw.line((patch_ctrl[0], patch_ctrl[1], patch_end[0], patch_end[1]), fill=(255, 255, 255), width=1)
            draw_dot(draw, patch_ctrl, COLORS["white"], radius=3)
        draw_dot(draw, patch_start, COLORS["white"], radius=4)
        draw_dot(draw, patch_end, COLORS["yellow"], radius=4)
    draw_text_box(draw, (6, 6), [title, *extra_lines], FONT_12)
    return canvas


def fit_ipm(points: list[tuple[float, float]], size: tuple[int, int], margin: int = 26):
    if not points:
        return lambda p: (margin, size[1] - margin)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if max_x - min_x < 1.0:
        max_x += 0.5
        min_x -= 0.5
    if max_y - min_y < 1.0:
        max_y += 0.5
        min_y -= 0.5
    scale = min((size[0] - 2 * margin) / (max_x - min_x), (size[1] - 2 * margin) / (max_y - min_y))

    def mapper(point: tuple[float, float]) -> tuple[float, float]:
        return (
            margin + (point[0] - min_x) * scale,
            size[1] - margin - (point[1] - min_y) * scale,
        )

    return mapper


def draw_ipm_panel(
    meta: dict[str, Any],
    title: str,
    overlays: list[tuple[list[tuple[float, float]], tuple[int, int, int], int, str]] | None = None,
    size: tuple[int, int] = (420, 300),
) -> Image.Image:
    canvas = Image.new("RGB", size, (8, 10, 12))
    draw = ImageDraw.Draw(canvas)
    base_lines = [
        (as_points(meta.get("bird_left")), COLORS["green"], 2, "bird_left"),
        (as_points(meta.get("bird_right")), COLORS["red"], 2, "bird_right"),
        (as_points(meta.get("bird_mid")), COLORS["mid"], 2, "bird_mid"),
        (as_points(meta.get("far_left")), COLORS["far_left"], 1, "far_left_raw"),
        (as_points(meta.get("far_right")), COLORS["far_right"], 1, "far_right_raw"),
    ]
    extra = overlays or []
    all_points: list[tuple[float, float]] = []
    for pts, _color, _width, _label in base_lines + extra:
        all_points.extend(pts)
    for key in ("circle_patch_start", "circle_patch_end", "circle_patch_control"):
        point = as_point(meta.get(key))
        if point:
            all_points.append(point)
    mapper = fit_ipm(all_points, size)
    for pts, color, width, _label in base_lines:
        draw_poly(draw, [mapper(p) for p in pts], color, width=width, radius=0)
    for pts, color, width, _label in extra:
        draw_poly(draw, [mapper(p) for p in pts], color, width=width, radius=0)
    for key, color in (
        ("circle_patch_start", COLORS["white"]),
        ("circle_patch_end", COLORS["yellow"]),
        ("circle_patch_control", COLORS["orange"]),
    ):
        point = as_point(meta.get(key))
        if point:
            draw_dot(draw, mapper(point), color, radius=4)
    draw_text_box(draw, (8, 8), [title], FONT_12)
    return canvas


def save_gif(path: Path, frames: list[Image.Image], duration: int = 850) -> None:
    if not frames:
        return
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
        optimize=False,
    )


def make_q1_timeline(
    out_dir: Path,
    metas: dict[int, dict[str, Any]],
    grays: dict[int, tuple[int, int, bytes]],
) -> None:
    frame_ids = [1193, 1194, 1198, 1202, 1206, 1210, 1214, 1217, 1219, 1220, 1221, 1222, 1223]
    frames: list[Image.Image] = []
    for frame_id in frame_ids:
        meta = metas[frame_id]
        image = frame_to_image(grays[frame_id])
        source = PATCH_SOURCE_NAMES.get(int(meta.get("circle_patch_start_source") or 0), "?")
        lines = [
            f"circle={CIRCLE_NAMES.get(meta.get('circle_type'), meta.get('circle_type'))} track={meta.get('track_type')}",
            f"Lpt0={meta.get('lpt0_index')} raw_left={meta.get('raw_left_count')} far_left={meta.get('far_left_count')}",
            f"start0(raw)={meta.get('start0')} patch_start={meta.get('circle_patch_start')} src={source}",
        ]
        frames.append(draw_raw_overlay(image, meta, f"Q1 timeline frame {frame_id}", lines))
    save_gif(out_dir / "q1_seed_jump_timeline_1193_1223.gif", frames, duration=750)


def make_q1_flow(
    out_dir: Path,
    meta: dict[str, Any],
    gray_frame: tuple[int, int, bytes],
) -> None:
    image = frame_to_image(gray_frame)
    frames: list[Image.Image] = []

    frame = image.copy()
    draw = ImageDraw.Draw(frame)
    lw = as_point(meta.get("longest_white_point"))
    top = as_point(meta.get("longest_white_top_point"))
    if lw and top:
        draw.line((lw[0], lw[1], top[0], top[1]), fill=COLORS["red"], width=2)
        draw_dot(draw, lw, COLORS["red"], 5)
        draw_dot(draw, top, COLORS["yellow"], 5)
    draw_text_box(
        draw,
        (6, 6),
        [
            "Step 1: longest-white column",
            f"x={meta.get('longest_white_point')} top={meta.get('longest_white_top_point')}",
            "This only sets the bottom scan center.",
        ],
        FONT_12,
    )
    frames.append(frame)

    frame = image.copy()
    draw = ImageDraw.Draw(frame)
    draw_dot(draw, as_point(meta.get("left_search_start")), COLORS["orange"], 5)
    draw_poly(draw, as_points(meta.get("raw_left")), COLORS["green"], 2)
    draw_text_box(
        draw,
        (6, 6),
        [
            "Step 2: near left line scan",
            f"left_search_start={meta.get('left_search_start')} raw_left={meta.get('raw_left_count')}",
            "At frame 1223 the near left line is lost.",
        ],
        FONT_12,
    )
    frames.append(frame)

    frame = image.copy()
    draw = ImageDraw.Draw(frame)
    draw_dot(draw, as_point(meta.get("start0")), COLORS["yellow"], 6)
    draw_text_box(
        draw,
        (6, 6),
        [
            "Step 3: RIGHT_OUT far-left seed",
            "Lpt0 is lost, so select_patch_start uses history.",
            f"start0(raw)={meta.get('start0')} patch_src={PATCH_SOURCE_NAMES.get(meta.get('circle_patch_start_source'), '?')}",
        ],
        FONT_12,
    )
    frames.append(frame)

    frame = image.copy()
    draw = ImageDraw.Draw(frame)
    start = as_point(meta.get("start0"))
    first_far = as_points(meta.get("far_left"))[0] if as_points(meta.get("far_left")) else None
    if start and first_far:
        arrow(draw, start, first_far, COLORS["yellow"], 2)
    draw_dot(draw, start, COLORS["yellow"], 6)
    draw_dot(draw, first_far, COLORS["far_left"], 4)
    draw_text_box(
        draw,
        (6, 6),
        [
            "Step 4: vertical/top-edge confirm",
            f"seed starts near {meta.get('start0')}, first far point {first_far}",
            "Then findline_lefthand_adaptive follows the edge.",
        ],
        FONT_12,
    )
    frames.append(frame)

    frame = draw_raw_overlay(
        image,
        meta,
        "Step 5: final arrays after RIGHT_OUT patch",
        [
            f"far_left={meta.get('far_left_count')} bird_left={meta.get('bird_left_count')} mid={meta.get('bird_mid_count')}",
            f"patch kind={PATCH_KIND_NAMES.get(meta.get('circle_patch_kind'), '?')} src=history",
        ],
    )
    frames.append(frame)
    save_gif(out_dir / "q1_codeflow_frame_1223.gif", frames, duration=1200)


def draw_corner_param_frame(
    gray: Image.Image,
    meta: dict[str, Any],
    left: CornerAnalysis,
    right: CornerAnalysis,
    params: CornerParams,
    note: str,
) -> Image.Image:
    raw_panel = gray.copy()
    draw = ImageDraw.Draw(raw_panel)
    draw_poly(draw, left.raw, COLORS["green"], 2)
    draw_poly(draw, right.raw, COLORS["green"], 2)
    draw_cross(draw, left.selected_raw, COLORS["red"], 6)
    draw_cross(draw, right.selected_raw, COLORS["red"], 6)
    for cand in left.candidates:
        raw = point_to_raw(left.sampled[cand.index]) if cand.index < len(left.sampled) else None
        draw_dot(draw, raw, COLORS["yellow"] if cand.accepted else COLORS["orange"], 2)
    for cand in right.candidates:
        raw = point_to_raw(right.sampled[cand.index]) if cand.index < len(right.sampled) else None
        draw_dot(draw, raw, COLORS["yellow"] if cand.accepted else COLORS["orange"], 2)
    draw_text_box(
        draw,
        (6, 6),
        [
            f"Q2 param: {params.label}",
            note,
            f"L idx={left.selected_index} raw={fmt_point(left.selected_raw)}",
            f"R idx={right.selected_index} raw={fmt_point(right.selected_raw)}",
        ],
        FONT_12,
    )

    ipm_panel = Image.new("RGB", (420, 260), (8, 10, 12))
    ipm_draw = ImageDraw.Draw(ipm_panel)
    all_points = left.sampled + right.sampled + as_points(meta.get("bird_mid"))
    mapper = fit_ipm(all_points, (420, 260))
    draw_poly(ipm_draw, [mapper(p) for p in left.sampled], COLORS["green"], 2)
    draw_poly(ipm_draw, [mapper(p) for p in right.sampled], COLORS["blue"], 2)
    draw_poly(ipm_draw, [mapper(p) for p in as_points(meta.get("bird_mid"))], COLORS["mid"], 2)
    for cand in left.candidates:
        color = COLORS["yellow"] if cand.accepted else (180, 130, 40)
        draw_dot(ipm_draw, mapper(left.sampled[cand.index]), color, 3)
        if cand.accepted:
            ipm_draw.text(mapper(left.sampled[cand.index]), f"L{cand.index}", fill=COLORS["white"], font=FONT_10)
    for cand in right.candidates:
        color = COLORS["yellow"] if cand.accepted else (180, 130, 40)
        draw_dot(ipm_draw, mapper(right.sampled[cand.index]), color, 3)
        if cand.accepted:
            ipm_draw.text(maper_shift(mapper(right.sampled[cand.index]), 4, 4), f"R{cand.index}", fill=COLORS["white"], font=FONT_10)
    if left.selected_ipm is not None:
        draw_dot(ipm_draw, mapper(left.selected_ipm), COLORS["red"], 5)
    if right.selected_ipm is not None:
        draw_dot(ipm_draw, mapper(right.selected_ipm), COLORS["red"], 5)
    draw_text_box(ipm_draw, (8, 8), ["IPM resampled + NMS candidates"], FONT_12)

    canvas = Image.new("RGB", (760, 300), (0, 0, 0))
    canvas.paste(raw_panel.resize((320 * 300 // 175, 300)), (0, 0))
    canvas.paste(ipm_panel, (340, 20))
    return canvas


def maper_shift(point: tuple[float, float], dx: float, dy: float) -> tuple[float, float]:
    return point[0] + dx, point[1] + dy


def fmt_point(point: tuple[float, float] | None) -> str:
    if point is None:
        return "None"
    return f"({point[0]:.1f},{point[1]:.1f})"


def make_q2_visuals(
    out_dir: Path,
    meta: dict[str, Any],
    gray_frame: tuple[int, int, bytes],
) -> dict[str, Any]:
    gray = frame_to_image(gray_frame)
    baseline = CornerParams()
    left = analyze_corner_line(as_points(meta.get("raw_left")), "left", baseline)
    right = analyze_corner_line(as_points(meta.get("raw_right")), "right", baseline)

    frames: list[Image.Image] = []
    frame = gray.copy()
    draw = ImageDraw.Draw(frame)
    draw_poly(draw, as_points(meta.get("raw_left")), COLORS["green"], 2)
    draw_poly(draw, as_points(meta.get("raw_right")), COLORS["green"], 2)
    draw_dot(draw, as_point(meta.get("left_search_start")), COLORS["orange"], 4)
    draw_dot(draw, as_point(meta.get("right_search_start")), COLORS["blue"], 4)
    draw_text_box(
        draw,
        (6, 6),
        [
            "Step 1: raw hand-traced near lines",
            f"raw_left={meta.get('raw_left_count')} raw_right={meta.get('raw_right_count')}",
            "The raw path contains the horizontal black gap near the false corner.",
        ],
        FONT_12,
    )
    frames.append(frame)

    frames.append(draw_corner_param_frame(gray, meta, left, right, baseline, "baseline corner scan"))

    frame = gray.copy()
    draw = ImageDraw.Draw(frame)
    draw_poly(draw, as_points(meta.get("raw_left")), COLORS["green"], 2)
    draw_poly(draw, as_points(meta.get("raw_right")), COLORS["green"], 2)
    draw_cross(draw, as_point(meta.get("lpt0_raw")), COLORS["red"], 7)
    draw_cross(draw, as_point(meta.get("lpt1_raw")), COLORS["red"], 7)
    draw_poly(draw, [point_to_raw(p) for p in as_points(meta.get("bird_mid")) if point_to_raw(p)], COLORS["mid"], 2)
    draw_text_box(
        draw,
        (6, 6),
        [
            "Step 3: selected corners truncate both near lines",
            f"Lpt0={meta.get('lpt0_index')} raw={meta.get('lpt0_raw')}  Lpt1={meta.get('lpt1_index')} raw={meta.get('lpt1_raw')}",
            f"bird_left/right after truncation={meta.get('bird_left_count')}/{meta.get('bird_right_count')}",
        ],
        FONT_12,
    )
    frames.append(frame)

    ipm_panel = draw_ipm_panel(
        meta,
        "Step 4: truncated IPM lines produce skewed middle line",
        overlays=[(left.sampled, (70, 140, 70), 1, "pre_left"), (right.sampled, (70, 110, 180), 1, "pre_right")],
        size=(760, 300),
    )
    frames.append(ipm_panel)
    save_gif(out_dir / "q2_corner_codeflow_frame_1434.gif", frames, duration=1200)

    variants = [
        (baseline, "current code"),
        (CornerParams(label="left_base_deg=78", left_base_deg=78.0), "raise left threshold: L corner can disappear"),
        (CornerParams(label="left_base_deg=62", left_base_deg=62.0), "lower left threshold: earlier weak false corners pass"),
        (CornerParams(label="angle_dist=0.06", angle_dist=0.06), "shorter angle window: very sensitive to short horizontal gaps"),
        (CornerParams(label="angle_dist=0.16", angle_dist=0.16), "longer angle window: corner moves later or is suppressed"),
        (CornerParams(label="right_xdiff_min=8", right_xdiff_min=8.0), "stricter right convex geometry rejects interior folds"),
        (CornerParams(label="nms_kernel=9", nms_kernel=9), "larger NMS suppresses nearby competing peaks"),
    ]
    param_frames: list[Image.Image] = []
    sweep_rows: list[dict[str, Any]] = []
    for params, note in variants:
        lres = analyze_corner_line(as_points(meta.get("raw_left")), "left", params)
        rres = analyze_corner_line(as_points(meta.get("raw_right")), "right", params)
        param_frames.append(draw_corner_param_frame(gray, meta, lres, rres, params, note))
        sweep_rows.append(
            {
                "label": params.label,
                "note": note,
                "left_index": lres.selected_index,
                "left_raw": list(lres.selected_raw) if lres.selected_raw else None,
                "right_index": rres.selected_index,
                "right_raw": list(rres.selected_raw) if rres.selected_raw else None,
                "accepted_left_candidates": [
                    {
                        "index": c.index,
                        "conf_deg": round(c.conf_deg, 2),
                        "threshold_deg": round(c.threshold_deg, 2),
                    }
                    for c in lres.candidates
                    if c.accepted
                ],
                "accepted_right_candidates": [
                    {
                        "index": c.index,
                        "conf_deg": round(c.conf_deg, 2),
                        "threshold_deg": round(c.threshold_deg, 2),
                    }
                    for c in rres.candidates
                    if c.accepted
                ],
            }
        )
    save_gif(out_dir / "q2_corner_parameter_sweep_1434.gif", param_frames, duration=1400)
    make_contact_sheet(param_frames, 2, out_dir / "q2_corner_parameter_sweep_contact.png")
    return {
        "baseline_left_index": left.selected_index,
        "baseline_left_raw": list(left.selected_raw) if left.selected_raw else None,
        "baseline_right_index": right.selected_index,
        "baseline_right_raw": list(right.selected_raw) if right.selected_raw else None,
        "sweep": sweep_rows,
    }


def make_contact_sheet(frames: list[Image.Image], columns: int, path: Path) -> None:
    if not frames:
        return
    thumb_w = max(frame.width for frame in frames)
    thumb_h = max(frame.height for frame in frames)
    rows = (len(frames) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * thumb_w, rows * thumb_h), (0, 0, 0))
    for index, frame in enumerate(frames):
        x = (index % columns) * thumb_w
        y = (index // columns) * thumb_h
        canvas.paste(frame, (x, y))
    canvas.save(path)


def make_q3_visuals(
    out_dir: Path,
    meta: dict[str, Any],
    gray_frame: tuple[int, int, bytes],
) -> dict[str, Any]:
    gray = frame_to_image(gray_frame)
    far_right_raw = as_points(meta.get("far_right"))
    far_right_ipm = [cal_rot(p) for p in far_right_raw]
    bird_right = as_points(meta.get("bird_right"))
    computed_center = shift_line_to_center(bird_right, "right", keep_nonmonotonic=False)

    frames: list[Image.Image] = []
    frame = gray.copy()
    draw = ImageDraw.Draw(frame)
    draw_poly(draw, far_right_raw, COLORS["far_right"], 2)
    draw_dot(draw, as_point(meta.get("start1")), COLORS["blue"], 5)
    draw_text_box(
        draw,
        (6, 6),
        [
            "Step 1: raw far_right is a top edge",
            f"start1(raw)={meta.get('start1')} far_right_count={meta.get('far_right_count')}",
            "It looks normal in raw image, but it is not a right lane boundary.",
        ],
        FONT_12,
    )
    frames.append(frame)

    ipm = draw_ipm_panel(
        meta,
        "Step 2: raw top edge projected into IPM",
        overlays=[(far_right_ipm, COLORS["blue"], 2, "projected_far_right")],
        size=(760, 300),
    )
    frames.append(ipm)

    frame = gray.copy()
    draw = ImageDraw.Draw(frame)
    draw_poly(draw, [point_to_raw(p) for p in bird_right if point_to_raw(p)], COLORS["red"], 2)
    draw_poly(draw, [point_to_raw(p) for p in as_points(meta.get("bird_mid")) if point_to_raw(p)], COLORS["mid"], 2)
    draw_dot(draw, point_to_raw(as_point(meta.get("circle_patch_start"))), COLORS["white"], 5)
    draw_dot(draw, point_to_raw(as_point(meta.get("circle_patch_end"))), COLORS["yellow"], 5)
    draw_text_box(
        draw,
        (6, 6),
        [
            "Step 3: CIRCLE_LEFT_OUT appends that farline into rpts1s",
            f"patch start={meta.get('circle_patch_start')} end={meta.get('circle_patch_end')} target={meta.get('circle_patch_target_idx')}",
            "The right boundary shown here is already contaminated.",
        ],
        FONT_12,
    )
    frames.append(frame)

    ipm2 = draw_ipm_panel(
        meta,
        "Step 4: track_type=2 shifts contaminated right line to center",
        overlays=[(computed_center, COLORS["white"], 2, "python_shifted_center")],
        size=(760, 300),
    )
    frames.append(ipm2)

    save_gif(out_dir / "q3_farline_to_wrong_birdline_3103.gif", frames, duration=1300)
    return {
        "far_right_raw_first": list(far_right_raw[0]) if far_right_raw else None,
        "far_right_raw_last": list(far_right_raw[-1]) if far_right_raw else None,
        "far_right_ipm_first": list(far_right_ipm[0]) if far_right_ipm else None,
        "far_right_ipm_last": list(far_right_ipm[-1]) if far_right_ipm else None,
        "computed_center_count": len(computed_center),
        "metadata_center_count": len(as_points(meta.get("bird_mid"))),
    }


def write_report(
    out_dir: Path,
    capture_dir: Path,
    metas: dict[int, dict[str, Any]],
    q2: dict[str, Any],
    q3: dict[str, Any],
) -> None:
    m1223 = metas[1223]
    m1434 = metas[1434]
    m3103 = metas[3103]
    lines = [
        "# Codex Offline Frame Issue Analysis",
        "",
        f"Capture: `{capture_dir}`",
        "",
        "## Frame 1223",
        "",
        f"- state: circle={CIRCLE_NAMES.get(m1223.get('circle_type'))}, track={m1223.get('track_type')}, cross={m1223.get('cross_type')}",
        f"- start0 raw: {m1223.get('start0')}; patch start source: {PATCH_SOURCE_NAMES.get(m1223.get('circle_patch_start_source'))}",
        f"- Lpt0 index: {m1223.get('lpt0_index')}; raw_left_count: {m1223.get('raw_left_count')}; far_left_count: {m1223.get('far_left_count')}",
        f"- longest white: {m1223.get('longest_white_point')} top {m1223.get('longest_white_top_point')}",
        "",
        "Artifacts: `q1_seed_jump_timeline_1193_1223.gif`, `q1_codeflow_frame_1223.gif`",
        "",
        "## Frame 1434",
        "",
        f"- state: circle={CIRCLE_NAMES.get(m1434.get('circle_type'))}, cross={CROSS_NAMES.get(m1434.get('cross_type'))}, track={m1434.get('track_type')}",
        f"- metadata corners: Lpt0 idx={m1434.get('lpt0_index')} raw={m1434.get('lpt0_raw')}; Lpt1 idx={m1434.get('lpt1_index')} raw={m1434.get('lpt1_raw')}",
        f"- python baseline reproduced: L idx={q2['baseline_left_index']} raw={q2['baseline_left_raw']}; R idx={q2['baseline_right_index']} raw={q2['baseline_right_raw']}",
        "",
        "Parameter sweep:",
    ]
    for row in q2["sweep"]:
        lines.append(
            f"- {row['label']}: L={row['left_index']} raw={row['left_raw']}; "
            f"R={row['right_index']} raw={row['right_raw']} ({row['note']})"
        )
    lines.extend(
        [
            "",
            "Artifacts: `q2_corner_codeflow_frame_1434.gif`, `q2_corner_parameter_sweep_1434.gif`",
            "",
            "## Frame 3103",
            "",
            f"- state: circle={CIRCLE_NAMES.get(m3103.get('circle_type'))}, track={m3103.get('track_type')}, cross={m3103.get('cross_type')}",
            f"- far_right raw first/last: {q3['far_right_raw_first']} -> {q3['far_right_raw_last']}",
            f"- far_right IPM first/last: {q3['far_right_ipm_first']} -> {q3['far_right_ipm_last']}",
            f"- patch: start={m3103.get('circle_patch_start')} end={m3103.get('circle_patch_end')} source={PATCH_SOURCE_NAMES.get(m3103.get('circle_patch_start_source'))} target={m3103.get('circle_patch_target_idx')}",
            f"- center counts: metadata={q3['metadata_center_count']}, python_shifted={q3['computed_center_count']}",
            "",
            "Artifacts: `q3_farline_to_wrong_birdline_3103.gif`",
        ]
    )
    (out_dir / "analysis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("capture_dir", nargs="?", default=str(CAPTURE_DEFAULT))
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    capture_dir = Path(args.capture_dir).expanduser().resolve()
    parsed_dir = capture_dir / "parsed"
    packet_file = capture_dir / "packets.lsfvudp"
    if not packet_file.exists():
        raise FileNotFoundError(packet_file)
    if not (parsed_dir / "metadata_records.jsonl").exists():
        raise FileNotFoundError(parsed_dir / "metadata_records.jsonl")
    out_dir = Path(args.output_dir).resolve() if args.output_dir else parsed_dir / "analysis_codex_frame_issues"
    out_dir.mkdir(parents=True, exist_ok=True)

    metas = load_metadata(parsed_dir)
    q1_ids = set(range(1193, 1231))
    needed_ids = q1_ids | {1434, 3103}
    grays = reconstruct_gray_frames(packet_file, needed_ids)

    for frame_id in (1223, 1434, 3103):
        overlay = draw_raw_overlay(
            frame_to_image(grays[frame_id]),
            metas[frame_id],
            f"frame {frame_id} full overlay",
            [
                f"circle={CIRCLE_NAMES.get(metas[frame_id].get('circle_type'))} cross={CROSS_NAMES.get(metas[frame_id].get('cross_type'), metas[frame_id].get('cross_type'))} track={metas[frame_id].get('track_type')}",
                f"raw L/R={metas[frame_id].get('raw_left_count')}/{metas[frame_id].get('raw_right_count')} far L/R={metas[frame_id].get('far_left_count')}/{metas[frame_id].get('far_right_count')}",
            ],
        )
        overlay.save(out_dir / f"frame_{frame_id}_overlay.png")

    make_q1_timeline(out_dir, metas, grays)
    make_q1_flow(out_dir, metas[1223], grays[1223])
    q2 = make_q2_visuals(out_dir, metas[1434], grays[1434])
    q3 = make_q3_visuals(out_dir, metas[3103], grays[3103])

    summary = {
        "capture_dir": str(capture_dir),
        "output_dir": str(out_dir),
        "frame_1223": {
            "circle_type": metas[1223].get("circle_type"),
            "track_type": metas[1223].get("track_type"),
            "start0": metas[1223].get("start0"),
            "lpt0_index": metas[1223].get("lpt0_index"),
            "circle_patch_start_source": metas[1223].get("circle_patch_start_source"),
            "raw_left_count": metas[1223].get("raw_left_count"),
        },
        "frame_1434": q2,
        "frame_3103": q3,
        "artifacts": sorted(p.name for p in out_dir.iterdir()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out_dir, capture_dir, metas, q2, q3)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
