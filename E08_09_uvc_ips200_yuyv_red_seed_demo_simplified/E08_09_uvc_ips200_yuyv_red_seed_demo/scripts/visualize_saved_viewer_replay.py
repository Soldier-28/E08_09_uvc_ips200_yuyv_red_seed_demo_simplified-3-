#!/usr/bin/env python3
"""Visualize an E08 saved viewer packet capture as an offline processing replay.

The saved packets contain transmitted GRAY8 frames plus synchronized debug
metadata. This tool reconstructs every GRAY8 frame, overlays the image
processing metadata, and applies the current left-out raw-farline endpoint rule
for visualization. It also replays frames where the old capture did not patch
but the current left-out raw top-edge gate should patch to far_right[-1].
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path("/home/seekfree/LS2K0300_Library")
PROJECT_ROOT = REPO_ROOT / "LS2K300_Library" / "Example" / "Motherboard_Demo" / "E8_camera" / "E08_09_uvc_ips200_yuyv_red_seed_demo"
FAST_VIEWER_DIR = REPO_ROOT / "tools" / "fast_viewer"
SCRIPT_DIR = PROJECT_ROOT / "scripts"
for path in (SCRIPT_DIR, FAST_VIEWER_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from parse_saved_viewer_packets import PartialFrame, iter_packet_records, parse_capture, resolve_packet_file  # noqa: E402
from ls2k_e08_03_viewer import FORMAT_GRAY8, HEADER_STRUCT, MAGIC  # noqa: E402


CIRCLE_NAMES = {
    0: "NONE",
    1: "LEFT_BEGIN",
    3: "LEFT_IN",
    5: "LEFT_RUNNING",
    7: "LEFT_OUT",
    9: "LEFT_END",
    2: "RIGHT_BEGIN",
    4: "RIGHT_IN",
    6: "RIGHT_RUNNING",
    8: "RIGHT_OUT",
    10: "RIGHT_END",
}
TRACK_NAMES = {0: "MIX/L", 1: "LEFT", 2: "RIGHT"}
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

ROT = [
    [-7.286756, -0.000000, 280.942761],
    [-6.105499, -0.939955, 309.452862],
    [-0.038159, -0.000000, 1.000000],
]
INV_ROT = [
    [-0.137235, -0.000000, 38.555256],
    [-0.832653, 0.501348, 78.784367],
    [-0.005237, -0.000000, 1.000000],
]

RAW_W = 320
RAW_H = 175
PANEL_W = 640
PANEL_H = 350
CANVAS_W = 1280
CANVAS_H = 720
TEXT_PANEL_H = CANVAS_H - PANEL_H

LEFT_RUNNING = 5
LEFT_OUT = 7
PATCH_LEFT_OUT_RIGHT = 2
PATCH_RIGHT_OUT_LEFT = 4
PATCH_SOURCE_CORNER = 5
PATCH_SOURCE_FAR_LINE = 9
SAMPLE_PIXEL_DIST = 0.02 * 55.0
CENTER_SHIFT_PX = 12.5
CENTER_STEP = 5
MAX_POINTS = 175
AIM_DISTANCE = 0.20
AIM_FORWARD_MIN = 6.0
AIM_FORWARD_FALLBACK_MIN = 1.5
RIGHT_TAIL_RAW_PTS_MIN = 90
RIGHT_TAIL_SEARCH_PTS = 64
RIGHT_TAIL_MIN_AFTER_PTS = 3
RIGHT_TAIL_BEFORE_PROBE_PTS = 12
RIGHT_TAIL_MIN_APPROACH_X = 6.0
RIGHT_TAIL_MIN_TURNBACK_X = 4.0
RIGHT_TAIL_MIN_FORWARD_Y = 3.0
RIGHT_TAIL_NEAREST_MAX_DIST = 7.0


def cal_rot_x(x: float, y: float) -> float:
    d = ROT[2][0] * y + ROT[2][1] * x + ROT[2][2]
    if abs(d) < 1e-4:
        d = 1e-4 if d > 0 else -1e-4
    return (ROT[1][0] * y + ROT[1][1] * x + ROT[1][2]) / d


def cal_rot_y(x: float, y: float) -> float:
    d = ROT[2][0] * y + ROT[2][1] * x + ROT[2][2]
    if abs(d) < 1e-4:
        d = 1e-4 if d > 0 else -1e-4
    return (ROT[0][0] * y + ROT[0][1] * x + ROT[0][2]) / d


def cal_inv_rot_x(x: float, y: float) -> float:
    d = INV_ROT[2][0] * y + INV_ROT[2][1] * x + 1.0
    if abs(d) < 1e-4:
        d = 1e-4 if d > 0 else -1e-4
    return (INV_ROT[1][0] * y + INV_ROT[1][1] * x + INV_ROT[1][2]) / d


def cal_inv_rot_y(x: float, y: float) -> float:
    d = INV_ROT[2][0] * y + INV_ROT[2][1] * x + 1.0
    if abs(d) < 1e-4:
        d = 1e-4 if d > 0 else -1e-4
    return (INV_ROT[0][0] * y + INV_ROT[0][1] * x + INV_ROT[0][2]) / d


def ipm_to_raw(pt: tuple[float, float]) -> tuple[float, float]:
    x, y = pt
    return cal_inv_rot_x(x, y), cal_inv_rot_y(x, y)


def raw_to_ipm(pt: tuple[float, float]) -> tuple[float, float]:
    x, y = pt
    return cal_rot_x(x, y), cal_rot_y(x, y)


def raw_top_edge_ready(far_right: list[tuple[float, float]]) -> bool:
    if len(far_right) < 40:
        return False
    first_x, first_y = far_right[0]
    last_x, last_y = far_right[-1]
    return first_y <= 100.0 and (first_x - last_x) >= 45.0 and (last_y - first_y) >= 0.0


def right_tail_turnback_corner(meta: dict[str, Any]) -> dict[str, Any] | None:
    circle_type = int(meta.get("circle_type", 0) or 0)
    if circle_type not in (LEFT_RUNNING, LEFT_OUT):
        return None
    raw_right = as_points(meta.get("raw_right"))
    bird_right = as_points(meta.get("bird_right"))
    if len(raw_right) < RIGHT_TAIL_RAW_PTS_MIN or len(bird_right) <= 2:
        return None

    tail_idx = len(raw_right) - 1
    search_begin = max(0, len(raw_right) - RIGHT_TAIL_SEARCH_PTS)
    min_idx = min(range(search_begin, len(raw_right)), key=lambda idx: raw_right[idx][0])
    if tail_idx - min_idx < RIGHT_TAIL_MIN_AFTER_PTS:
        return None

    before_idx = max(search_begin, min_idx - RIGHT_TAIL_BEFORE_PROBE_PTS)
    approach_x = raw_right[before_idx][0] - raw_right[min_idx][0]
    turnback_x = raw_right[tail_idx][0] - raw_right[min_idx][0]
    forward_y = raw_right[min_idx][1] - raw_right[tail_idx][1]
    if (approach_x < RIGHT_TAIL_MIN_APPROACH_X
            or turnback_x < RIGHT_TAIL_MIN_TURNBACK_X
            or forward_y < RIGHT_TAIL_MIN_FORWARD_Y):
        return None

    corner_ipm = raw_to_ipm(raw_right[min_idx])
    best_idx = min(
        range(len(bird_right)),
        key=lambda idx: math.hypot(bird_right[idx][0] - corner_ipm[0], bird_right[idx][1] - corner_ipm[1]),
    )
    best_dist = math.hypot(bird_right[best_idx][0] - corner_ipm[0], bird_right[best_idx][1] - corner_ipm[1])
    if best_dist > RIGHT_TAIL_NEAREST_MAX_DIST:
        return None

    return {
        "rpts_idx": best_idx,
        "raw_idx": min_idx,
        "raw": raw_right[min_idx],
        "ipm": corner_ipm,
        "turnback_x": turnback_x,
        "forward_y": forward_y,
        "approach_x": approach_x,
        "nearest_dist": best_dist,
    }


def left_out_corner_start_from_raw(meta: dict[str, Any]) -> tuple[float, float] | None:
    lpt1_raw = as_point(meta.get("lpt1_raw"))
    if lpt1_raw is None:
        return None
    return raw_to_ipm(lpt1_raw)


def clamp_steps(dist: float) -> int:
    return max(3, min(30, int(dist / 2.0)))


def bezier_points(
    start: tuple[float, float],
    end: tuple[float, float],
    curve_factor: float,
    steps: int | None = None,
    control: tuple[float, float] | None = None,
) -> tuple[list[tuple[float, float]], tuple[float, float], int, float]:
    sx, sy = start
    ex, ey = end
    dist = math.hypot(ex - sx, ey - sy)
    if dist < 1.0:
        dist = 1.0
    if control is None:
        mid_x = (sx + ex) / 2.0
        mid_y = (sy + ey) / 2.0
        dx = ex - sx
        dy = ey - sy
        nx = -dy / dist
        ny = dx / dist
        control = (mid_x + nx * (dist * curve_factor), mid_y + ny * (dist * curve_factor))
    if steps is None:
        steps = clamp_steps(dist)
    cx, cy = control
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        pts.append((u * u * sx + 2.0 * u * t * cx + t * t * ex,
                    u * u * sy + 2.0 * u * t * cy + t * t * ey))
    return pts, control, steps, dist


def sanitize_monotonic_path(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(pts) <= 1:
        return pts
    out = [pts[0]]
    for point in pts[1:]:
        if point[1] < (out[-1][1] - 0.5):
            out.append(point)
    return out


def smooth_path(
    pts: list[tuple[float, float]],
    passes: int = 1,
) -> list[tuple[float, float]]:
    if len(pts) <= 2 or passes <= 0:
        return pts
    out = list(pts)
    for _ in range(passes):
        nxt = [out[0]]
        for prev_pt, point, next_pt in zip(out, out[1:], out[2:]):
            nxt.append(((prev_pt[0] + point[0] * 2.0 + next_pt[0]) * 0.25,
                        (prev_pt[1] + point[1] * 2.0 + next_pt[1]) * 0.25))
        nxt.append(out[-1])
        out = nxt
    return out


def align_single_shifted_centerline_bottom(
    pts: list[tuple[float, float]],
    reference_y: float,
) -> list[tuple[float, float]]:
    if len(pts) <= 1:
        return pts
    first_diff = abs(pts[0][1] - reference_y)
    best_index = 0
    best_diff = first_diff
    for index, point in enumerate(pts[1:], start=1):
        diff = abs(point[1] - reference_y)
        if diff < best_diff:
            best_diff = diff
            best_index = index
    if best_index <= 0 or (first_diff - best_diff) < 1.0 or (len(pts) - best_index) < 3:
        return pts
    return pts[best_index:]


def resample_points(
    pts: list[tuple[float, float]],
    dist: float = SAMPLE_PIXEL_DIST,
    max_points: int = MAX_POINTS,
) -> list[tuple[float, float]]:
    if not pts:
        return []
    out = [pts[0]]
    dist_acc = 0.0
    dist_next = dist
    for idx in range(len(pts) - 1):
        x0, y0 = pts[idx]
        x1, y1 = pts[idx + 1]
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
            nx = dy
            ny = -dx
            fallback = (-1.0, 0.0)
        else:
            nx = -dy
            ny = dx
            fallback = (1.0, 0.0)
        length = math.hypot(nx, ny)
        if length > 1e-3:
            nx /= length
            ny /= length
        else:
            nx, ny = fallback
        shifted.append((point[0] + nx * CENTER_SHIFT_PX, point[1] + ny * CENTER_SHIFT_PX))
    shifted = align_single_shifted_centerline_bottom(shifted, line[0][1])
    if not keep_nonmonotonic:
        shifted = sanitize_monotonic_path(shifted)
    shifted = smooth_path(shifted)
    return resample_points(shifted)


def get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if font_path.exists():
        return ImageFont.truetype(str(font_path), size)
    return ImageFont.load_default()


FONT_10 = get_font(10)
FONT_12 = get_font(12)
FONT_14 = get_font(14)
FONT_16 = get_font(16)


def as_point(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, list) or len(value) < 2:
        return None
    if value[0] is None or value[1] is None:
        return None
    return float(value[0]), float(value[1])


def as_points(value: Any) -> list[tuple[float, float]]:
    if not isinstance(value, list):
        return []
    pts: list[tuple[float, float]] = []
    for p in value:
        point = as_point(p)
        if point is not None:
            pts.append(point)
    return pts


def draw_poly(draw: ImageDraw.ImageDraw, pts: list[tuple[float, float]], color: tuple[int, int, int], width: int = 1) -> None:
    if len(pts) >= 2:
        draw.line(pts, fill=color, width=width, joint="curve")


def draw_dots(draw: ImageDraw.ImageDraw, pts: list[tuple[float, float]], color: tuple[int, int, int], r: int = 1) -> None:
    for x, y in pts:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def draw_dot(draw: ImageDraw.ImageDraw, pt: tuple[float, float] | None, color: tuple[int, int, int], r: int = 4) -> None:
    if pt is None:
        return
    x, y = pt
    draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=(0, 0, 0), width=1)


def draw_cross(draw: ImageDraw.ImageDraw, pt: tuple[float, float] | None, color: tuple[int, int, int], r: int = 5, width: int = 2) -> None:
    if pt is None:
        return
    x, y = pt
    draw.line((x - r, y - r, x + r, y + r), fill=color, width=width)
    draw.line((x - r, y + r, x + r, y - r), fill=color, width=width)


def draw_text_box(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.ImageFont, fill=(255, 255, 255)) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    draw.rectangle((bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2), fill=(0, 0, 0))
    draw.text((x, y), text, font=font, fill=fill)


def compute_current_patch(meta: dict[str, Any]) -> dict[str, Any]:
    far_right = as_points(meta.get("far_right"))
    tail_corner = right_tail_turnback_corner(meta)
    patch = {
        "active": bool(meta.get("circle_patch_active")),
        "activated": False,
        "changed": False,
        "tail_corner": tail_corner,
        "geometry_ok": True,
        "start_ipm": as_point(meta.get("circle_patch_start")),
        "end_ipm": as_point(meta.get("circle_patch_end")),
        "control_ipm": as_point(meta.get("circle_patch_control")),
        "target_idx": int(meta.get("circle_patch_target_idx", -1) or -1),
        "old_target_idx": int(meta.get("circle_patch_target_idx", -1) or -1),
        "steps": int(meta.get("circle_patch_steps", 0) or 0),
        "dist": float(meta.get("circle_patch_dist", 0.0) or 0.0),
        "curve_factor": float(meta.get("circle_patch_curve_factor", 0.0) or 0.0),
        "kind": int(meta.get("circle_patch_kind", 0) or 0),
        "source": int(meta.get("circle_patch_start_source", 0) or 0),
        "old_end_ipm": as_point(meta.get("circle_patch_end")),
    }

    flags = meta.get("flags") or {}
    can_activate_left_out_corner_patch = (
        not patch["active"]
        and int(meta.get("circle_type", 0) or 0) == LEFT_OUT
        and bool(flags.get("Lpt1_found"))
        and raw_top_edge_ready(far_right)
    )
    if can_activate_left_out_corner_patch:
        start_ipm = left_out_corner_start_from_raw(meta)
        end_ipm = raw_to_ipm(far_right[-1]) if far_right else None
        if start_ipm is not None and end_ipm is not None:
            dist = math.hypot(end_ipm[0] - start_ipm[0], end_ipm[1] - start_ipm[1])
            geometry_ok = (70.0 <= end_ipm[0] <= 285.0
                           and 35.0 <= end_ipm[1] <= 210.0
                           and dist >= 25.0)
            if geometry_ok:
                patch.update({
                    "active": True,
                    "activated": True,
                    "changed": True,
                    "geometry_ok": True,
                    "start_ipm": start_ipm,
                    "end_ipm": end_ipm,
                    "control_ipm": None,
                    "target_idx": len(far_right) - 1,
                    "old_target_idx": -1,
                    "steps": clamp_steps(dist),
                    "dist": dist,
                    "curve_factor": 0.3,
                    "kind": PATCH_LEFT_OUT_RIGHT,
                    "source": PATCH_SOURCE_CORNER,
                    "old_end_ipm": None,
                })

    if not patch["active"] or patch["start_ipm"] is None or patch["end_ipm"] is None:
        patch["active"] = False
        return patch

    if patch["source"] == PATCH_SOURCE_FAR_LINE:
        if patch["kind"] == PATCH_LEFT_OUT_RIGHT:
            direct_line = as_points(meta.get("bird_right"))
        elif patch["kind"] == PATCH_RIGHT_OUT_LEFT:
            direct_line = as_points(meta.get("bird_left"))
        else:
            direct_line = []
        if not direct_line:
            direct_line = [patch["start_ipm"], patch["end_ipm"]]
        patch.update({
            "curve_ipm": direct_line,
            "curve_raw": [ipm_to_raw(point) for point in direct_line],
        })
        return patch

    curve_factor = patch["curve_factor"] if abs(patch["curve_factor"]) > 1e-6 else 0.3

    is_current_left_out_far_start_bug = (
        int(meta.get("circle_type", 0) or 0) == LEFT_OUT
        and patch["kind"] == PATCH_LEFT_OUT_RIGHT
        and patch["source"] == PATCH_SOURCE_CORNER
        and len(far_right) > 0
        and patch["old_target_idx"] != len(far_right) - 1
    )
    if is_current_left_out_far_start_bug:
        target_idx = len(far_right) - 1
        end_ipm = raw_to_ipm(far_right[target_idx])
        dist = math.hypot(end_ipm[0] - patch["start_ipm"][0], end_ipm[1] - patch["start_ipm"][1])
        geometry_ok = (70.0 <= end_ipm[0] <= 285.0
                       and 35.0 <= end_ipm[1] <= 210.0
                       and dist >= 25.0)
        patch.update({
            "changed": True,
            "geometry_ok": geometry_ok,
            "end_ipm": end_ipm,
            "target_idx": target_idx,
            "steps": clamp_steps(dist),
            "dist": dist,
        })

    pts, control, steps, dist = bezier_points(
        patch["start_ipm"],
        patch["end_ipm"],
        curve_factor,
        steps=patch["steps"] if patch["steps"] > 0 and not patch["changed"] else None,
        control=patch["control_ipm"] if not patch["changed"] else None,
    )
    patch.update({
        "control_ipm": control,
        "steps": steps,
        "dist": dist,
        "curve_ipm": pts,
        "curve_raw": [ipm_to_raw(p) for p in pts],
    })
    return patch


def reconstruct_current_right_line(meta: dict[str, Any], patch: dict[str, Any]) -> list[tuple[float, float]]:
    bird_right = as_points(meta.get("bird_right"))
    if not patch.get("changed") or not patch.get("geometry_ok") or not patch.get("active"):
        tail_corner = patch.get("tail_corner")
        if (int(meta.get("circle_type", 0) or 0) == LEFT_RUNNING
                and isinstance(tail_corner, dict)
                and tail_corner.get("rpts_idx") is not None):
            keep = max(1, min(len(bird_right), int(tail_corner["rpts_idx"]) + 1))
            return bird_right[:keep]
        return bird_right

    lpt1_index = int(meta.get("lpt1_index", -1) or -1)
    prefix_count = max(0, min(len(bird_right), lpt1_index + 1))
    right_line = list(bird_right[:prefix_count])
    start_ipm = patch.get("start_ipm")
    if start_ipm is not None:
        if right_line:
            right_line[-1] = start_ipm
        else:
            right_line.append(start_ipm)

    curve_ipm = patch.get("curve_ipm") or []
    if len(curve_ipm) > 1:
        right_line.extend(curve_ipm[1:])

    far_right = as_points(meta.get("far_right"))
    target_idx = int(patch.get("target_idx", -1))
    if 0 <= target_idx + 1 < len(far_right):
        right_line.extend(raw_to_ipm(point) for point in far_right[target_idx + 1:])
    return right_line


def compute_current_centerline(meta: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    track_type = int(meta.get("track_type", 0) or 0)
    left_line = as_points(meta.get("bird_left"))
    right_line = reconstruct_current_right_line(meta, patch)
    right_line_truncated = len(right_line) < len(as_points(meta.get("bird_right")))
    center_ipm: list[tuple[float, float]] = []
    source = "none"

    if track_type == 1 and len(left_line) > 2:
        center_ipm = shift_line_to_center(left_line, "left")
        source = "left_shift"
    elif track_type == 2 and len(right_line) > 2:
        keep_patch = (
            int(meta.get("circle_type", 0) or 0) == LEFT_OUT
            and bool(patch.get("active"))
            and int(patch.get("kind", 0) or 0) == PATCH_LEFT_OUT_RIGHT
        )
        center_ipm = shift_line_to_center(right_line, "right", keep_nonmonotonic=False)
        if keep_patch:
            source = "right_shift_patch_normal"
        elif right_line_truncated:
            source = "right_shift_corner_truncate"
        else:
            source = "right_shift"
    elif track_type == 0 and len(left_line) > 10 and len(right_line) > 10:
        count = min(len(left_line), len(right_line))
        center_ipm = [
            ((left_line[i][0] + right_line[i][0]) * 0.5,
             (left_line[i][1] + right_line[i][1]) * 0.5)
            for i in range(count)
        ]
        center_ipm = resample_points(sanitize_monotonic_path(center_ipm))
        source = "dual_average"

    aim = compute_current_aim(meta, center_ipm)

    return {
        "right_ipm": right_line,
        "center_ipm": center_ipm,
        "center_raw": [ipm_to_raw(point) for point in center_ipm],
        "aim_ipm": aim["ipm"],
        "aim_raw": aim["raw"],
        "source": source,
        "changed": (
            bool(patch.get("changed"))
            or right_line_truncated
            or source == "right_shift_patch_normal"
        ) and bool(center_ipm),
        "right_line_truncated": right_line_truncated,
    }


def compute_current_aim(meta: dict[str, Any], center_ipm: list[tuple[float, float]]) -> dict[str, Any]:
    if not center_ipm:
        return {"ipm": None, "raw": None}
    car = as_point(meta.get("car_pos")) or (160.0, 175.0)
    preferred = max(0, min(len(center_ipm) - 1, int(round(AIM_DISTANCE / 0.02))))
    selected: int | None = None
    for idx in range(preferred, len(center_ipm)):
        if (car[1] - center_ipm[idx][1]) >= AIM_FORWARD_MIN:
            selected = idx
            break
    if selected is None:
        for idx in range(preferred - 1, -1, -1):
            if (car[1] - center_ipm[idx][1]) >= AIM_FORWARD_MIN:
                selected = idx
                break
    if selected is None:
        best_idx = max(range(len(center_ipm)), key=lambda idx: car[1] - center_ipm[idx][1])
        if (car[1] - center_ipm[best_idx][1]) >= AIM_FORWARD_FALLBACK_MIN:
            selected = best_idx
    if selected is None:
        return {"ipm": None, "raw": None}
    aim_ipm = center_ipm[selected]
    return {"ipm": aim_ipm, "raw": ipm_to_raw(aim_ipm)}


def fit_ipm_transform(meta: dict[str, Any], patch: dict[str, Any], center: dict[str, Any]) -> tuple[float, float, float, float]:
    pts = []
    for key in ("bird_left", "bird_right", "bird_mid"):
        pts.extend(as_points(meta.get(key)))
    if patch.get("active"):
        pts.extend(patch.get("curve_ipm") or [])
    pts.extend(center.get("right_ipm") or [])
    pts.extend(center.get("center_ipm") or [])
    if not pts:
        pts = [(100.0, 110.0), (220.0, 190.0)]
    min_x = min(p[0] for p in pts) - 8.0
    max_x = max(p[0] for p in pts) + 8.0
    min_y = min(p[1] for p in pts) - 8.0
    max_y = max(p[1] for p in pts) + 8.0
    if max_x - min_x < 10.0:
        max_x += 5.0
        min_x -= 5.0
    if max_y - min_y < 10.0:
        max_y += 5.0
        min_y -= 5.0
    return min_x, max_x, min_y, max_y


def make_ipm_mapper(bounds: tuple[float, float, float, float], origin: tuple[int, int], size: tuple[int, int]):
    min_x, max_x, min_y, max_y = bounds
    ox, oy = origin
    w, h = size
    pad = 22

    def mapper(pt: tuple[float, float]) -> tuple[float, float]:
        x, y = pt
        sx = (x - min_x) / max(1.0, max_x - min_x)
        sy = (y - min_y) / max(1.0, max_y - min_y)
        return ox + pad + sx * (w - 2 * pad), oy + pad + sy * (h - 2 * pad)

    return mapper


def paste_scaled(canvas: Image.Image, panel: Image.Image, xy: tuple[int, int]) -> None:
    canvas.paste(panel.resize((PANEL_W, PANEL_H), Image.Resampling.NEAREST), xy)


def draw_raw_panel(gray: Image.Image, meta: dict[str, Any]) -> Image.Image:
    panel = gray.convert("RGB")
    draw = ImageDraw.Draw(panel)
    draw_poly(draw, as_points(meta.get("raw_left")), (70, 240, 130), 1)
    draw_poly(draw, as_points(meta.get("raw_right")), (60, 255, 70), 1)
    draw_poly(draw, as_points(meta.get("raw_mid")), (255, 255, 255), 1)
    draw_poly(draw, as_points(meta.get("far_left")), (255, 180, 60), 2)
    draw_poly(draw, as_points(meta.get("far_right")), (60, 170, 255), 2)
    draw_dot(draw, as_point(meta.get("left_search_start")), (255, 160, 60), 3)
    draw_dot(draw, as_point(meta.get("right_search_start")), (80, 220, 255), 3)
    draw_dot(draw, as_point(meta.get("longest_white_point")), (255, 255, 0), 3)
    draw_dot(draw, as_point(meta.get("longest_white_top_point")), (255, 220, 0), 3)
    draw_cross(draw, as_point(meta.get("lpt0_raw")), (255, 80, 80), 5)
    draw_cross(draw, as_point(meta.get("lpt1_raw")), (255, 0, 255), 5)
    draw_cross(draw, as_point(meta.get("far_lpt0_raw")), (255, 140, 40), 5)
    draw_cross(draw, as_point(meta.get("far_lpt1_raw")), (40, 200, 255), 5)
    draw_text_box(draw, (4, 4), "raw gray + line extraction", FONT_10)
    return panel


def draw_patch_panel(gray: Image.Image, meta: dict[str, Any], patch: dict[str, Any], center: dict[str, Any]) -> Image.Image:
    panel = gray.convert("RGB")
    draw = ImageDraw.Draw(panel)
    draw_poly(draw, as_points(meta.get("raw_left")), (70, 220, 120), 1)
    draw_poly(draw, as_points(meta.get("raw_right")), (60, 255, 70), 1)
    draw_poly(draw, as_points(meta.get("far_right")), (60, 170, 255), 2)
    draw_poly(draw, as_points(meta.get("raw_mid")), (130, 130, 130), 1)
    if patch.get("active"):
        old_end = as_point(meta.get("circle_patch_end"))
        old_target_idx = patch.get("old_target_idx", -1)
        far_right = as_points(meta.get("far_right"))
        old_target_raw = far_right[old_target_idx] if 0 <= old_target_idx < len(far_right) else (ipm_to_raw(old_end) if old_end else None)
        old_curve = []
        start = as_point(meta.get("circle_patch_start"))
        control = as_point(meta.get("circle_patch_control"))
        if start is not None and old_end is not None:
            old_curve = [ipm_to_raw(p) for p in bezier_points(
                start,
                old_end,
                float(meta.get("circle_patch_curve_factor", 0.3) or 0.3),
                steps=int(meta.get("circle_patch_steps", 0) or 0) or None,
                control=control,
            )[0]]
        if patch.get("changed"):
            draw_poly(draw, old_curve, (255, 75, 60), 2)
            draw_cross(draw, old_target_raw, (255, 40, 40), 5)
        draw_poly(draw, patch.get("curve_raw") or [], (255, 230, 35), 3 if patch.get("changed") else 2)
        draw_dots(draw, patch.get("curve_raw") or [], (255, 255, 255), 1)
        draw_dot(draw, ipm_to_raw(patch["start_ipm"]), (255, 255, 255), 4)
        draw_dot(draw, ipm_to_raw(patch["end_ipm"]), (255, 230, 35), 5)
    tail_corner = patch.get("tail_corner")
    if isinstance(tail_corner, dict) and center.get("right_line_truncated"):
        draw_cross(draw, tail_corner.get("raw"), (255, 0, 255), 5)
    draw_poly(draw, center.get("center_raw") or [], (255, 255, 255), 2)
    old_aim = as_point(meta.get("aim_point_raw"))
    current_aim = center.get("aim_raw")
    if old_aim is not None and current_aim is not None:
        draw_dot(draw, old_aim, (120, 130, 140), 2)
    draw_dot(draw, current_aim if current_aim is not None else old_aim, (0, 255, 255), 4)
    title = "current-code circle/center replay"
    if patch.get("activated"):
        title += f"  inactive->far[{patch['target_idx']}]"
    elif patch.get("changed"):
        title += f"  far[0]->far[{patch['target_idx']}]"
    draw_text_box(draw, (4, 4), title, FONT_10)
    return panel


def draw_bird_panel(canvas: Image.Image, meta: dict[str, Any], patch: dict[str, Any], center: dict[str, Any], xy: tuple[int, int]) -> None:
    ox, oy = xy
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((ox, oy, ox + PANEL_W - 1, oy + TEXT_PANEL_H - 1), fill=(18, 21, 27), outline=(58, 64, 75))
    bounds = fit_ipm_transform(meta, patch, center)
    map_pt = make_ipm_mapper(bounds, (ox, oy), (PANEL_W, TEXT_PANEL_H))
    draw_poly(draw, [map_pt(p) for p in as_points(meta.get("bird_left"))], (70, 240, 130), 2)
    draw_poly(draw, [map_pt(p) for p in as_points(meta.get("bird_right"))], (45, 150, 55), 1)
    draw_poly(draw, [map_pt(p) for p in center.get("right_ipm", [])], (60, 255, 70), 2)
    draw_poly(draw, [map_pt(p) for p in as_points(meta.get("bird_mid"))], (105, 110, 120), 1)
    draw_poly(draw, [map_pt(p) for p in center.get("center_ipm", [])], (255, 255, 255), 2)
    old_aim = as_point(meta.get("aim_point_ipm"))
    current_aim = center.get("aim_ipm")
    if old_aim is not None and current_aim is not None:
        draw_dot(draw, map_pt(old_aim), (115, 125, 140), 3)
    draw_dot(draw, map_pt(current_aim) if current_aim is not None else (map_pt(old_aim) if old_aim else None), (0, 255, 255), 5)
    tail_corner = patch.get("tail_corner")
    if isinstance(tail_corner, dict) and center.get("right_line_truncated"):
        draw_cross(draw, map_pt(tail_corner["ipm"]), (255, 0, 255), 5)
    if patch.get("active"):
        old_curve = []
        start = as_point(meta.get("circle_patch_start"))
        old_end = as_point(meta.get("circle_patch_end"))
        control = as_point(meta.get("circle_patch_control"))
        if start is not None and old_end is not None:
            old_curve = bezier_points(
                start,
                old_end,
                float(meta.get("circle_patch_curve_factor", 0.3) or 0.3),
                steps=int(meta.get("circle_patch_steps", 0) or 0) or None,
                control=control,
            )[0]
        if patch.get("changed"):
            draw_poly(draw, [map_pt(p) for p in old_curve], (255, 75, 60), 2)
            draw_cross(draw, map_pt(old_end) if old_end else None, (255, 50, 40), 5)
        draw_poly(draw, [map_pt(p) for p in patch.get("curve_ipm", [])], (255, 230, 35), 3)
        draw_dot(draw, map_pt(patch["start_ipm"]), (255, 255, 255), 4)
        draw_dot(draw, map_pt(patch["end_ipm"]), (255, 230, 35), 5)
    draw.text((ox + 8, oy + 8), "IPM bird view: current right-line shift center", font=FONT_12, fill=(240, 244, 250))


def draw_status_panel(canvas: Image.Image, meta: dict[str, Any], patch: dict[str, Any], center: dict[str, Any], xy: tuple[int, int], progress: float) -> None:
    ox, oy = xy
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((ox, oy, ox + PANEL_W - 1, oy + TEXT_PANEL_H - 1), fill=(22, 24, 30), outline=(58, 64, 75))
    circle_type = int(meta.get("circle_type", 0) or 0)
    track_type = int(meta.get("track_type", 0) or 0)
    flags = meta.get("flags") or {}
    lines = [
        f"frame {meta.get('frame_id')}   circle={CIRCLE_NAMES.get(circle_type, circle_type)}   track={TRACK_NAMES.get(track_type, track_type)}",
        f"raw L/R/M={meta.get('raw_left_count', 0)}/{meta.get('raw_right_count', 0)}/{meta.get('raw_mid_count', 0)}   far L/R={meta.get('far_left_count', 0)}/{meta.get('far_right_count', 0)}",
        f"bird L/R/M={meta.get('bird_left_count', 0)}/{meta.get('bird_right_count', 0)}/{meta.get('bird_mid_count', 0)}",
        f"Lpt0={flags.get('Lpt0_found')} Lpt1={flags.get('Lpt1_found')} farLpt0={flags.get('far_lpt0_found')} farLpt1={flags.get('far_lpt1_found')}",
        f"guide={float(meta.get('guide', 0.0) or 0.0):.1f} pure={float(meta.get('pure_angle', 0.0) or 0.0):.1f} aim={center.get('aim_ipm') or meta.get('aim_point_ipm')}",
        f"current center={center.get('source')} pts={len(center.get('center_ipm') or [])}  old metadata mid is gray",
    ]
    tail_corner = patch.get("tail_corner")
    if isinstance(tail_corner, dict) and center.get("right_line_truncated"):
        lines.append(
            f"tail corner raw={tuple(round(v) for v in tail_corner['raw'])} idx={tail_corner['rpts_idx']} "
            f"turnback={tail_corner['turnback_x']:.0f} forward={tail_corner['forward_y']:.0f}"
        )
    if patch.get("active"):
        if patch.get("activated"):
            change = "current-code patch activated"
        elif patch.get("changed"):
            change = "current-code endpoint changed"
        else:
            change = "metadata endpoint kept"
        lines.extend([
            f"patch kind={patch['kind']} src={PATCH_SOURCE_NAMES.get(patch['source'], patch['source'])} target {patch['old_target_idx']} -> {patch['target_idx']}",
            f"patch dist={patch['dist']:.1f} steps={patch['steps']} geometry_ok={patch['geometry_ok']}   {change}",
        ])
    else:
        lines.append("patch inactive")

    y = oy + 12
    for i, line in enumerate(lines):
        fill = (255, 230, 80) if "current-code endpoint changed" in line or "current-code patch activated" in line else (235, 239, 247)
        draw.text((ox + 12, y), line, font=FONT_14 if i == 0 else FONT_12, fill=fill)
        y += 26 if i == 0 else 22

    bar_x = ox + 12
    bar_y = oy + TEXT_PANEL_H - 38
    bar_w = PANEL_W - 24
    draw.rectangle((bar_x, bar_y, bar_x + bar_w, bar_y + 10), fill=(56, 61, 72))
    draw.rectangle((bar_x, bar_y, bar_x + int(bar_w * progress), bar_y + 10), fill=(255, 230, 35))
    draw.text((bar_x, bar_y + 15), "full offline replay progress", font=FONT_10, fill=(190, 197, 208))


def compose_frame(gray: Image.Image, meta: dict[str, Any], patch: dict[str, Any], center: dict[str, Any], progress: float) -> Image.Image:
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (12, 14, 18))
    paste_scaled(canvas, draw_raw_panel(gray, meta), (0, 0))
    paste_scaled(canvas, draw_patch_panel(gray, meta, patch, center), (PANEL_W, 0))
    draw_bird_panel(canvas, meta, patch, center, (0, PANEL_H))
    draw_status_panel(canvas, meta, patch, center, (PANEL_W, PANEL_H), progress)
    return canvas


def load_metadata(metadata_path: Path) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    metadata: dict[int, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    with metadata_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            record = json.loads(line)
            frame_id = int(record.get("frame_id", -1))
            meta = record.get("metadata") or {}
            metadata[frame_id] = meta
            records.append(record)
    return metadata, records


def ensure_parsed(capture_path: Path) -> Path:
    capture_dir, packet_file = resolve_packet_file(capture_path)
    parsed = capture_dir / "parsed"
    summary = parsed / "summary.json"
    metadata = parsed / "metadata_records.jsonl"
    frames = parsed / "frames_index.jsonl"
    if summary.exists() and metadata.exists() and frames.exists():
        return parsed
    parse_capture(capture_dir, packet_file, parsed, compact_records=True, limit_packets=None)
    return parsed


def iter_gray_frames(packet_file: Path):
    partial: PartialFrame | None = None
    for record in iter_packet_records(packet_file):
        if len(record.packet) < HEADER_STRUCT.size:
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
            _flags,
            timestamp_ms,
        ) = HEADER_STRUCT.unpack_from(record.packet, 0)
        if magic != MAGIC or frame_format != FORMAT_GRAY8:
            continue
        payload = record.packet[HEADER_STRUCT.size:]
        if len(payload) != chunk_size:
            continue
        if partial is None or partial.frame_id != frame_id:
            partial = PartialFrame(frame_id, frame_size, chunk_count, width, height, timestamp_ms)
        complete = partial.add_chunk(chunk_index, chunk_offset, payload, record.packet_index, record.timestamp_ns)
        if complete:
            yield frame_id, width, height, timestamp_ms, bytes(partial.buffer)
            partial = None


def make_timeline(records: list[dict[str, Any]], changed_frames: set[int], output_path: Path) -> None:
    metas = [(int(r["frame_id"]), r.get("metadata") or {}) for r in records]
    if not metas:
        return
    min_frame = min(fid for fid, _ in metas)
    max_frame = max(fid for fid, _ in metas)
    width = 1800
    height = 360
    img = Image.new("RGB", (width, height), (18, 20, 25))
    draw = ImageDraw.Draw(img)
    margin = 58
    plot_w = width - margin * 2
    colors = {
        0: (90, 96, 110),
        1: (90, 140, 255),
        3: (75, 210, 120),
        5: (255, 215, 70),
        7: (255, 120, 70),
        9: (190, 110, 255),
    }

    def x_for(fid: int) -> int:
        return margin + int((fid - min_frame) / max(1, max_frame - min_frame) * plot_w)

    last_x = x_for(metas[0][0])
    last_circle = int(metas[0][1].get("circle_type", 0) or 0)
    y0 = 70
    y1 = 130
    for fid, meta in metas[1:]:
        x = x_for(fid)
        draw.rectangle((last_x, y0, max(x, last_x + 1), y1), fill=colors.get(last_circle, (160, 160, 160)))
        last_x = x
        last_circle = int(meta.get("circle_type", 0) or 0)
    draw.rectangle((last_x, y0, x_for(max_frame), y1), fill=colors.get(last_circle, (160, 160, 160)))

    patch_y = 185
    for fid, meta in metas:
        if int(meta.get("circle_patch_active", 0) or 0):
            x = x_for(fid)
            draw.line((x, patch_y - 28, x, patch_y + 28), fill=(255, 90, 80), width=1)
    for fid in sorted(changed_frames):
        x = x_for(fid)
        draw.line((x, patch_y - 33, x, patch_y + 33), fill=(255, 230, 35), width=1)

    angle_y = 280
    prev = None
    for fid, meta in metas:
        pure = float(meta.get("pure_angle", 0.0) or 0.0)
        y = angle_y - int(max(-80.0, min(80.0, pure)) / 80.0 * 50.0)
        x = x_for(fid)
        if prev is not None:
            draw.line((prev[0], prev[1], x, y), fill=(90, 200, 255), width=1)
        prev = (x, y)

    draw.text((margin, 24), f"offline replay timeline frames {min_frame}-{max_frame}", font=FONT_16, fill=(245, 247, 252))
    draw.text((margin, 48), "circle state bands", font=FONT_12, fill=(205, 211, 222))
    draw.text((margin, 145), "patch events: red=metadata patch, yellow=current-code activated/endpoint changed", font=FONT_12, fill=(205, 211, 222))
    draw.text((margin, 235), "pure_angle curve", font=FONT_12, fill=(205, 211, 222))
    legend_x = margin
    legend_y = 326
    for key in (0, 1, 3, 5, 7, 9):
        draw.rectangle((legend_x, legend_y, legend_x + 18, legend_y + 12), fill=colors[key])
        draw.text((legend_x + 24, legend_y - 2), CIRCLE_NAMES[key], font=FONT_10, fill=(220, 225, 235))
        legend_x += 150
    img.save(output_path)


def make_contact_sheet(frame_paths: list[Path], output_path: Path, cols: int = 4, thumb_size: tuple[int, int] = (320, 180)) -> None:
    if not frame_paths:
        return
    rows = math.ceil(len(frame_paths) / cols)
    sheet = Image.new("RGB", (cols * thumb_size[0], rows * thumb_size[1]), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    for idx, path in enumerate(frame_paths):
        try:
            img = Image.open(path).convert("RGB").resize(thumb_size, Image.Resampling.BILINEAR)
        except OSError:
            continue
        x = (idx % cols) * thumb_size[0]
        y = (idx // cols) * thumb_size[1]
        sheet.paste(img, (x, y))
        draw.rectangle((x, y, x + thumb_size[0] - 1, y + 18), fill=(0, 0, 0))
        draw.text((x + 5, y + 3), path.stem, font=FONT_10, fill=(255, 255, 255))
    sheet.save(output_path, quality=86)


def write_index(output_dir: Path, manifest: dict[str, Any]) -> None:
    frames_json = json.dumps(manifest["frames"], ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>E08 Offline Replay Current Code</title>
  <style>
    body {{ margin: 0; background: #121419; color: #eef2f8; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    main {{ max-width: 1320px; margin: 0 auto; padding: 18px; }}
    h1 {{ margin: 0 0 10px; font-size: 22px; }}
    p {{ color: #c9d0dc; line-height: 1.45; }}
    .toolbar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 12px 0; }}
    button {{ background: #273140; color: #f3f6fb; border: 1px solid #435064; border-radius: 6px; padding: 8px 12px; cursor: pointer; }}
    button:hover {{ background: #344158; }}
    input[type=range] {{ flex: 1 1 520px; min-width: 260px; }}
    .frame {{ width: 100%; background: #000; border: 1px solid #354052; }}
    .links {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 14px 0 18px; }}
    a {{ color: #8ec8ff; }}
    code {{ color: #f4d35e; }}
  </style>
</head>
<body>
  <main>
    <h1>E08 Offline Replay, Current Code Visualization</h1>
    <p>
      Capture: <code>{manifest["capture"]}</code><br>
      Frames: <code>{manifest["frame_count"]}</code>.
      Yellow patch means the current code activated a LEFT_OUT patch that was
      absent in the saved metadata, or changed its endpoint to far_right[-1].
    </p>
    <div class="links">
      <a href="timeline.png">timeline.png</a>
      <a href="keyframes.jpg">keyframes.jpg</a>
      <a href="sample_preview.gif">sample_preview.gif</a>
      <a href="manifest.json">manifest.json</a>
    </div>
    <div class="toolbar">
      <button id="prev">Prev</button>
      <button id="play">Play</button>
      <button id="next">Next</button>
      <span id="label"></span>
      <input id="slider" type="range" min="0" max="{max(0, manifest["frame_count"] - 1)}" value="0">
    </div>
    <img id="frame" class="frame" src="" alt="offline replay frame">
  </main>
  <script>
    const frames = {frames_json};
    const frameImg = document.getElementById('frame');
    const slider = document.getElementById('slider');
    const label = document.getElementById('label');
    let idx = 0;
    let timer = null;
    function show(i) {{
      idx = Math.max(0, Math.min(frames.length - 1, i));
      const f = frames[idx];
      frameImg.src = f.path;
      slider.value = idx;
      label.textContent = `${{idx + 1}}/${{frames.length}} frame=${{f.frame_id}} circle=${{f.circle}} changed=${{f.changed ? 'yes' : 'no'}}`;
    }}
    function stop() {{
      if (timer) clearInterval(timer);
      timer = null;
      document.getElementById('play').textContent = 'Play';
    }}
    document.getElementById('prev').onclick = () => {{ stop(); show(idx - 1); }};
    document.getElementById('next').onclick = () => {{ stop(); show(idx + 1); }};
    document.getElementById('play').onclick = () => {{
      if (timer) {{ stop(); return; }}
      document.getElementById('play').textContent = 'Pause';
      timer = setInterval(() => show((idx + 1) % frames.length), 80);
    }};
    slider.oninput = () => {{ stop(); show(parseInt(slider.value, 10)); }};
    window.addEventListener('keydown', (e) => {{
      if (e.key === 'ArrowLeft') {{ stop(); show(idx - 1); }}
      if (e.key === 'ArrowRight') {{ stop(); show(idx + 1); }}
      if (e.key === ' ') {{ e.preventDefault(); document.getElementById('play').click(); }}
    }});
    show(0);
  </script>
</body>
</html>
"""
    (output_dir / "index.html").write_text(html, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an all-frame visual replay for a saved E08 viewer capture.")
    parser.add_argument("capture", type=Path, help="Capture directory or packets.lsfvudp file.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: <capture>/parsed/current_code_replay")
    parser.add_argument("--max-frames", type=int, default=0, help="Debug limit. 0 means all frames.")
    parser.add_argument("--jpeg-quality", type=int, default=78)
    parser.add_argument("--sample-gif-step", type=int, default=24)
    parser.add_argument("--clean", action="store_true", help="Delete the output directory before generating.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    capture_dir, packet_file = resolve_packet_file(args.capture)
    parsed_dir = ensure_parsed(capture_dir)
    output_dir = args.output_dir.expanduser().resolve() if args.output_dir else parsed_dir / "current_code_replay"
    frames_dir = output_dir / "frames"
    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    metadata, records = load_metadata(parsed_dir / "metadata_records.jsonl")
    frame_entries: list[dict[str, Any]] = []
    changed_frames: set[int] = set()
    keyframe_paths: list[Path] = []
    gif_frames: list[Image.Image] = []
    last_circle: int | None = None
    rendered = 0

    for frame_id, width, height, _timestamp_ms, payload in iter_gray_frames(packet_file):
        meta = metadata.get(frame_id)
        if meta is None:
            continue
        gray = Image.frombytes("L", (width, height), payload)
        patch = compute_current_patch(meta)
        center = compute_current_centerline(meta, patch)
        if patch.get("changed") or center.get("changed"):
            changed_frames.add(frame_id)

        circle = int(meta.get("circle_type", 0) or 0)
        image = compose_frame(gray, meta, patch, center, rendered / max(1, len(metadata)))
        rel_path = Path("frames") / f"frame_{frame_id:05d}.jpg"
        output_path = output_dir / rel_path
        image.save(output_path, quality=args.jpeg_quality, optimize=False)

        frame_entries.append({
            "frame_id": frame_id,
            "path": str(rel_path),
            "circle": CIRCLE_NAMES.get(circle, str(circle)),
            "track": TRACK_NAMES.get(int(meta.get("track_type", 0) or 0), str(meta.get("track_type"))),
            "changed": bool(patch.get("changed")),
            "activated": bool(patch.get("activated")),
            "center_changed": bool(center.get("changed")),
            "center_source": center.get("source"),
            "center_count": len(center.get("center_ipm") or []),
            "patch_active": bool(patch.get("active")),
            "corner_truncated": bool(center.get("right_line_truncated")),
            "current_aim": center.get("aim_ipm"),
        })

        if last_circle != circle or patch.get("changed") or rendered % 300 == 0:
            if len(keyframe_paths) < 80:
                keyframe_paths.append(output_path)
        last_circle = circle

        if args.sample_gif_step > 0 and rendered % args.sample_gif_step == 0:
            gif_frames.append(image.resize((480, 270), Image.Resampling.BILINEAR))

        rendered += 1
        if args.max_frames > 0 and rendered >= args.max_frames:
            break
        if rendered % 500 == 0:
            print(f"rendered {rendered} frames...", flush=True)

    make_timeline(records, changed_frames, output_dir / "timeline.png")
    make_contact_sheet(keyframe_paths, output_dir / "keyframes.jpg")
    if gif_frames:
        gif_frames[0].save(
            output_dir / "sample_preview.gif",
            save_all=True,
            append_images=gif_frames[1:],
            duration=80,
            loop=0,
            optimize=False,
        )

    manifest = {
        "capture": str(capture_dir),
        "packet_file": str(packet_file),
        "parsed_dir": str(parsed_dir),
        "output_dir": str(output_dir),
        "frame_count": len(frame_entries),
        "changed_frame_count": len(changed_frames),
        "changed_frames_first": sorted(changed_frames)[:40],
        "changed_frames_last": sorted(changed_frames)[-40:],
        "frames": frame_entries,
        "notes": [
            "GRAY8 frames are reconstructed from packets.lsfvudp.",
            "Line/corner/center metadata comes from the synchronized viewer metadata in the capture.",
            "LEFT_OUT current-corner patch endpoint is replayed with the current source rule: target far_right[-1].",
            "LEFT_OUT patched centerline uses the normal right-line vector shift path.",
            "LEFT_RUNNING right-line tail turnback corners are replayed to show current-code truncation and aim fallback.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_index(output_dir, manifest)
    print(json.dumps({
        "output_dir": str(output_dir),
        "index": str(output_dir / "index.html"),
        "frames": len(frame_entries),
        "changed_frame_count": len(changed_frames),
        "timeline": str(output_dir / "timeline.png"),
        "keyframes": str(output_dir / "keyframes.jpg"),
        "sample_preview": str(output_dir / "sample_preview.gif"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
