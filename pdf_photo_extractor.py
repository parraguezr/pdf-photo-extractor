#!/usr/bin/env python3
"""
PDF Photo Extractor
-------------------
Automatically extracts, isolates, and crops individual physical photo prints
from scanned photo album pages stored in PDF format.

Uses a multi-signal computer vision algorithm:
  - Line Segment Detection (LSD) for physical print edge detection
  - Border-connected scanner ocean flood-fill
  - LAB color space discontinuity profile scoring
  - Polaroid white frame detection
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

try:
    import cv2
    import numpy as np
    import pymupdf  # PyMuPDF
except ImportError as e:
    sys.exit(
        f"Missing required dependency ({e}). Please install requirements: pip install -r requirements.txt"
    )


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return self.w * self.h

    def clipped(self, width: int, height: int) -> "Box":
        x1 = max(0, min(width, self.x))
        y1 = max(0, min(height, self.y))
        x2 = max(x1 + 1, min(width, self.x2))
        y2 = max(y1 + 1, min(height, self.y2))
        return Box(x1, y1, x2 - x1, y2 - y1)

    def to_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}


@dataclass
class LineCluster:
    coord: float
    intervals: list[tuple[float, float]]
    total_length: float


@dataclass
class DetectionContext:
    image: np.ndarray
    lab: np.ndarray
    ocean: np.ndarray
    vertical_line_mask: np.ndarray
    horizontal_line_mask: np.ndarray
    vertical_clusters: list[LineCluster]
    horizontal_clusters: list[LineCluster]


def _apply_page_rotation(image: np.ndarray, rotation: int) -> np.ndarray:
    rotation %= 360
    if rotation == 0:
        return image
    if rotation == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if rotation == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported PDF page rotation: {rotation}")


def extract_page_image(pdf_path: Path, fallback_dpi: int = 400) -> np.ndarray:
    """Extract embedded scan image from PDF; fallback to rendering if not a single raster image."""
    doc = pymupdf.open(pdf_path)
    try:
        if len(doc) < 1:
            raise ValueError(f"Empty PDF file: {pdf_path.name}")

        page = doc[0]
        images = page.get_images(full=True)

        if len(images) == 1:
            xref = images[0][0]
            extracted = doc.extract_image(xref)
            encoded = np.frombuffer(extracted["image"], dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is not None:
                return _apply_page_rotation(image, page.rotation)

        zoom = fallback_dpi / 72.0
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    finally:
        doc.close()


def resize_for_detection(
    native_image: np.ndarray, target_long_side: int = 3600
) -> tuple[np.ndarray, float, float]:
    h, w = native_image.shape[:2]
    scale = target_long_side / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(native_image, (new_w, new_h), interpolation=interpolation)
    return resized, w / new_w, h / new_h


def scanner_ocean_mask(image: np.ndarray) -> np.ndarray:
    """Return binary mask of scanner background connected to page border."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    candidate = ((hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 195)).astype(np.uint8)

    count, labels, _, _ = cv2.connectedComponentsWithStats(candidate, 8)
    touches_border = np.zeros(count, dtype=bool)
    touches_border[np.unique(labels[0, :])] = True
    touches_border[np.unique(labels[-1, :])] = True
    touches_border[np.unique(labels[:, 0])] = True
    touches_border[np.unique(labels[:, -1])] = True
    touches_border[0] = False

    ocean = touches_border[labels].astype(np.uint8)
    border = max(4, int(round(min(image.shape[:2]) * 0.004)))
    ocean[:border, :] = 1
    ocean[-border:, :] = 1
    ocean[:, :border] = 1
    ocean[:, -border:] = 1
    return ocean


def _merge_intervals(
    intervals: Iterable[tuple[float, float]], tolerance: float
) -> list[tuple[float, float]]:
    sorted_intervals = sorted(intervals)
    merged: list[list[float]] = []
    for start, end in sorted_intervals:
        if not merged or start > merged[-1][1] + tolerance:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(a, b) for a, b in merged]


def _cluster_axis_lines(
    lines: Sequence[tuple[float, float, float, float]],
    orientation: str,
    coordinate_tolerance: float,
    min_length: float,
) -> list[LineCluster]:
    entries: list[tuple[float, float, float]] = []
    for x1, y1, x2, y2 in lines:
        if orientation == "vertical":
            coord = (x1 + x2) / 2.0
            start, end = sorted((y1, y2))
        else:
            coord = (y1 + y2) / 2.0
            start, end = sorted((x1, x2))
        if end - start >= min_length:
            entries.append((coord, start, end))

    entries.sort(key=lambda item: item[0])
    groups: list[list[tuple[float, float, float]]] = []
    for entry in entries:
        if not groups:
            groups.append([entry])
            continue
        previous_coord = float(np.mean([item[0] for item in groups[-1]]))
        if abs(entry[0] - previous_coord) <= coordinate_tolerance:
            groups[-1].append(entry)
        else:
            groups.append([entry])

    clusters: list[LineCluster] = []
    for group in groups:
        coord = float(np.median([item[0] for item in group]))
        intervals = _merge_intervals(
            [(item[1], item[2]) for item in group], coordinate_tolerance
        )
        clusters.append(
            LineCluster(
                coord=coord,
                intervals=intervals,
                total_length=sum(end - start for start, end in intervals),
            )
        )
    return clusters


def detect_axis_lines(
    image: np.ndarray, detector_long_side: int = 1200
) -> tuple[np.ndarray, np.ndarray, list[LineCluster], list[LineCluster]]:
    """Detect long near-horizontal and near-vertical print-edge segments using LSD."""
    h, w = image.shape[:2]
    scale = detector_long_side / float(max(h, w))
    small_w = max(1, int(round(w * scale)))
    small_h = max(1, int(round(h * scale)))
    small = cv2.resize(image, (small_w, small_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    detected = detector.detect(gray)[0]

    vertical_small = np.zeros((small_h, small_w), dtype=np.uint8)
    horizontal_small = np.zeros_like(vertical_small)
    vertical_lines: list[tuple[float, float, float, float]] = []
    horizontal_lines: list[tuple[float, float, float, float]] = []

    if detected is not None:
        minimum_small_length = min(small_h, small_w) * 0.03
        for x1, y1, x2, y2 in detected[:, 0, :]:
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            length = math.hypot(dx, dy)
            if length < minimum_small_length:
                continue

            angle = abs(math.degrees(math.atan2(dy, dx))) % 180.0
            horizontal_deviation = min(angle, 180.0 - angle)
            vertical_deviation = abs(angle - 90.0)

            if horizontal_deviation < 4.0:
                cv2.line(
                    horizontal_small,
                    (round(float(x1)), round(float(y1))),
                    (round(float(x2)), round(float(y2))),
                    255,
                    5,
                )
                horizontal_lines.append((x1, y1, x2, y2))
            elif vertical_deviation < 4.0:
                cv2.line(
                    vertical_small,
                    (round(float(x1)), round(float(y1))),
                    (round(float(x2)), round(float(y2))),
                    255,
                    5,
                )
                vertical_lines.append((x1, y1, x2, y2))

    vertical_mask = cv2.resize(
        vertical_small, (w, h), interpolation=cv2.INTER_NEAREST
    )
    horizontal_mask = cv2.resize(
        horizontal_small, (w, h), interpolation=cv2.INTER_NEAREST
    )

    inverse_scale = 1.0 / scale
    vertical_full = [
        tuple(float(value) * inverse_scale for value in line)
        for line in vertical_lines
    ]
    horizontal_full = [
        tuple(float(value) * inverse_scale for value in line)
        for line in horizontal_lines
    ]

    tolerance = max(8.0, min(h, w) * 0.00625)
    minimum_full_length = min(h, w) * 0.05
    vertical_clusters = _cluster_axis_lines(
        vertical_full, "vertical", tolerance, minimum_full_length
    )
    horizontal_clusters = _cluster_axis_lines(
        horizontal_full, "horizontal", tolerance, minimum_full_length
    )

    return vertical_mask, horizontal_mask, vertical_clusters, horizontal_clusters


def build_context(image: np.ndarray) -> DetectionContext:
    ocean = scanner_ocean_mask(image)
    vertical_mask, horizontal_mask, vertical_clusters, horizontal_clusters = (
        detect_axis_lines(image)
    )
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    return DetectionContext(
        image=image,
        lab=lab,
        ocean=ocean,
        vertical_line_mask=vertical_mask,
        horizontal_line_mask=horizontal_mask,
        vertical_clusters=vertical_clusters,
        horizontal_clusters=horizontal_clusters,
    )


def _region_profiles(
    context: DetectionContext, region: Box
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    x, y, w, h = region.x, region.y, region.w, region.h
    distance = max(2, int(round(min(context.image.shape[:2]) / 800.0)))

    lab = context.lab[y : y + h, x : x + w]
    vertical_delta = np.linalg.norm(
        lab[:, 2 * distance :, :] - lab[:, : -2 * distance, :], axis=2
    )
    vertical_edge_support = (vertical_delta > 18.0).mean(axis=0)

    horizontal_delta = np.linalg.norm(
        lab[2 * distance :, :, :] - lab[: -2 * distance, :, :], axis=2
    )
    horizontal_edge_support = (horizontal_delta > 18.0).mean(axis=1)

    ocean = context.ocean[y : y + h, x : x + w].astype(np.float32)
    vertical_lines = (
        context.vertical_line_mask[y : y + h, x : x + w] > 0
    ).astype(np.float32)
    horizontal_lines = (
        context.horizontal_line_mask[y : y + h, x : x + w] > 0
    ).astype(np.float32)

    strip = max(5, 2 * distance + 1)
    vertical_gap = cv2.blur(ocean, (strip, 1)).mean(axis=0)[distance : w - distance]
    horizontal_gap = cv2.blur(ocean, (1, strip)).mean(axis=1)[
        distance : h - distance
    ]
    vertical_line_support = cv2.blur(vertical_lines, (strip, 1)).mean(axis=0)[
        distance : w - distance
    ]
    horizontal_line_support = cv2.blur(horizontal_lines, (1, strip)).mean(axis=1)[
        distance : h - distance
    ]

    return (
        vertical_edge_support,
        vertical_gap,
        vertical_line_support,
        horizontal_edge_support,
        horizontal_gap,
        horizontal_line_support,
        distance,
    )


def _local_peaks(
    values: np.ndarray, lower: int, upper: int, minimum_distance: int
) -> list[int]:
    lower = max(1, lower)
    upper = min(len(values) - 1, upper)
    candidates = [
        index
        for index in range(lower, upper)
        if values[index] >= values[index - 1]
        and values[index] >= values[index + 1]
    ]
    candidates.sort(key=lambda index: float(values[index]), reverse=True)

    selected: list[int] = []
    for index in candidates:
        if all(abs(index - previous) >= minimum_distance for previous in selected):
            selected.append(index)
            if len(selected) >= 50:
                break
    return selected


def _best_cut(
    context: DetectionContext, region: Box
) -> tuple[str, int, float] | None:
    page_h, page_w = context.image.shape[:2]
    page_area = page_w * page_h
    minimum_side = max(120, int(round(min(page_h, page_w) * 0.125)))
    minimum_area = page_area * 0.012

    if (
        region.w < 2 * minimum_side
        or region.h < 2 * minimum_side
        or region.area < 2 * minimum_area
    ):
        return None

    (
        vertical_edge,
        vertical_gap,
        vertical_line,
        horizontal_edge,
        horizontal_gap,
        horizontal_line,
        distance,
    ) = _region_profiles(context, region)

    foreground = 1 - context.ocean[
        region.y : region.y2, region.x : region.x2
    ]
    minimum_peak_distance = max(10, int(round(min(page_h, page_w) * 0.008)))
    cuts: list[tuple[float, str, int]] = []

    def evaluate_orientation(
        orientation: str,
        edge: np.ndarray,
        gap: np.ndarray,
        line: np.ndarray,
        dimension: int,
        orthogonal_dimension: int,
    ) -> None:
        composite = gap + 0.8 * edge + 1.2 * line
        lower = max(minimum_side, int(round(dimension * 0.08))) - distance
        upper = min(dimension - minimum_side, int(round(dimension * 0.92))) - distance

        for profile_index in _local_peaks(
            composite, lower, upper, minimum_peak_distance
        ):
            position = profile_index + distance
            edge_score = float(edge[profile_index])
            gap_score = float(gap[profile_index])
            line_score = float(line[profile_index])

            valid = (
                (gap_score > 0.52 and (edge_score > 0.35 or line_score > 0.35))
                or (edge_score > 0.74 and line_score > 0.25)
                or (line_score > 0.65 and edge_score > 0.25)
                or edge_score > 0.92
            )
            if not valid:
                continue

            if min(
                position * orthogonal_dimension,
                (dimension - position) * orthogonal_dimension,
            ) < minimum_area:
                continue

            if orientation == "vertical":
                occupancy_a = float(foreground[:, :position].mean())
                occupancy_b = float(foreground[:, position:].mean())
            else:
                occupancy_a = float(foreground[:position, :].mean())
                occupancy_b = float(foreground[position:, :].mean())

            if min(occupancy_a, occupancy_b) < 0.025:
                continue

            balance = min(position, dimension - position) / (dimension / 2.0)
            score = gap_score + 0.8 * edge_score + 1.2 * line_score + 0.05 * balance
            cuts.append((score, orientation, position))

    evaluate_orientation(
        "vertical",
        vertical_edge,
        vertical_gap,
        vertical_line,
        region.w,
        region.h,
    )
    evaluate_orientation(
        "horizontal",
        horizontal_edge,
        horizontal_gap,
        horizontal_line,
        region.h,
        region.w,
    )

    if not cuts:
        return None
    score, orientation, position = max(cuts, key=lambda item: item[0])
    return orientation, position, score


def partition_page(
    context: DetectionContext, region: Box | None = None, depth: int = 0
) -> list[Box]:
    if region is None:
        h, w = context.image.shape[:2]
        region = Box(0, 0, w, h)

    if depth >= 8:
        return [region]

    cut = _best_cut(context, region)
    if cut is None:
        return [region]

    orientation, position, _ = cut
    if orientation == "vertical":
        first = Box(region.x, region.y, position, region.h)
        second = Box(region.x + position, region.y, region.w - position, region.h)
    else:
        first = Box(region.x, region.y, region.w, position)
        second = Box(region.x, region.y + position, region.w, region.h - position)

    return partition_page(context, first, depth + 1) + partition_page(
        context, second, depth + 1
    )


def _dominant_component_box(context: DetectionContext, cell: Box) -> Box | None:
    foreground = (
        1 - context.ocean[cell.y : cell.y2, cell.x : cell.x2]
    ).astype(np.uint8) * 255

    kernel_size = max(3, int(round(min(cell.w, cell.h) * 0.005)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_size, kernel_size)
    )
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)

    count, _, stats, _ = cv2.connectedComponentsWithStats(
        (foreground > 0).astype(np.uint8), 8
    )
    candidates: list[tuple[int, int, int, int, int]] = []
    for label in range(1, count):
        x, y, w, h, area = [int(value) for value in stats[label]]
        if area >= cell.area * 0.005:
            candidates.append((area, x, y, w, h))

    if not candidates:
        return None

    _, x, y, w, h = max(candidates, key=lambda item: item[0])
    return Box(cell.x + x, cell.y + y, w, h)


def _interval_overlap_fraction(
    intervals: Sequence[tuple[float, float]], start: float, end: float
) -> float:
    if end <= start:
        return 0.0
    overlap = 0.0
    for interval_start, interval_end in intervals:
        overlap += max(0.0, min(interval_end, end) - max(interval_start, start))
    return overlap / (end - start)


def _white_fraction(image: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> float:
    h, w = image.shape[:2]
    left = max(0, min(w, int(round(x1))))
    top = max(0, min(h, int(round(y1))))
    right = max(0, min(w, int(round(x2))))
    bottom = max(0, min(h, int(round(y2))))
    if right <= left or bottom <= top:
        return 0.0
    hsv = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    return float(((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 170)).mean())


def refine_cell(context: DetectionContext, cell: Box) -> Box | None:
    component = _dominant_component_box(context, cell)
    if component is None:
        return None

    page_h, page_w = context.image.shape[:2]
    maximum_expansion = 0.42
    minimum_overlap = 0.35

    left_candidates: list[float] = []
    right_candidates: list[float] = []
    top_candidates: list[float] = []
    bottom_candidates: list[float] = []

    for cluster in context.vertical_clusters:
        overlap = _interval_overlap_fraction(
            cluster.intervals, component.y, component.y2
        )
        if overlap < minimum_overlap:
            continue
        coordinate = cluster.coord
        if (
            cell.x - 5 <= coordinate <= component.x + 15
            and component.x - coordinate <= maximum_expansion * cell.w
        ):
            left_candidates.append(coordinate)
        if (
            component.x2 - 15 <= coordinate <= cell.x2 + 5
            and coordinate - component.x2 <= maximum_expansion * cell.w
        ):
            right_candidates.append(coordinate)

    for cluster in context.horizontal_clusters:
        overlap = _interval_overlap_fraction(
            cluster.intervals, component.x, component.x2
        )
        if overlap < minimum_overlap:
            continue
        coordinate = cluster.coord
        if (
            cell.y - 5 <= coordinate <= component.y + 15
            and component.y - coordinate <= maximum_expansion * cell.h
        ):
            top_candidates.append(coordinate)
        if (
            component.y2 - 15 <= coordinate <= cell.y2 + 5
            and coordinate - component.y2 <= maximum_expansion * cell.h
        ):
            bottom_candidates.append(coordinate)

    if component.x >= 25:
        left_candidates = [value for value in left_candidates if value >= 15]
    if component.x2 <= page_w - 25:
        right_candidates = [value for value in right_candidates if value <= page_w - 15]
    if component.y >= 25:
        top_candidates = [value for value in top_candidates if value >= 15]
    if component.y2 <= page_h - 25:
        bottom_candidates = [value for value in bottom_candidates if value <= page_h - 15]

    nearest_left = max(left_candidates, default=float(component.x))
    nearest_right = min(right_candidates, default=float(component.x2))
    nearest_top = max(top_candidates, default=float(component.y))
    nearest_bottom = min(bottom_candidates, default=float(component.y2))

    outer_left = min(left_candidates, default=nearest_left)
    outer_right = max(right_candidates, default=nearest_right)
    outer_top = min(top_candidates, default=nearest_top)
    outer_bottom = max(bottom_candidates, default=nearest_bottom)

    outer_left = max(float(cell.x), outer_left)
    outer_right = min(float(cell.x2), outer_right)
    outer_top = max(float(cell.y), outer_top)
    outer_bottom = min(float(cell.y2), outer_bottom)

    ring_scores: list[float] = []
    if nearest_left - outer_left > 8:
        ring_scores.append(
            _white_fraction(
                context.image,
                outer_left,
                outer_top,
                nearest_left,
                outer_bottom,
            )
        )
    if outer_right - nearest_right > 8:
        ring_scores.append(
            _white_fraction(
                context.image,
                nearest_right,
                outer_top,
                outer_right,
                outer_bottom,
            )
        )
    if nearest_top - outer_top > 8:
        ring_scores.append(
            _white_fraction(
                context.image,
                outer_left,
                outer_top,
                outer_right,
                nearest_top,
            )
        )
    if outer_bottom - nearest_bottom > 8:
        ring_scores.append(
            _white_fraction(
                context.image,
                outer_left,
                nearest_bottom,
                outer_right,
                outer_bottom,
            )
        )

    expanded_sides = sum(
        [
            nearest_left - outer_left > 12,
            outer_right - nearest_right > 12,
            nearest_top - outer_top > 12,
            outer_bottom - nearest_bottom > 12,
        ]
    )
    use_outer_frame = (
        expanded_sides >= 3
        and len(ring_scores) >= 3
        and sum(score > 0.58 for score in ring_scores) >= 3
        and float(np.mean(ring_scores)) > 0.65
    )

    if use_outer_frame:
        left, right = outer_left, outer_right
        top, bottom = outer_top, outer_bottom
    else:
        left, right = nearest_left, nearest_right
        top, bottom = nearest_top, nearest_bottom

        close_fraction = 0.015
        if nearest_left - outer_left < close_fraction * cell.w:
            left = outer_left
        if outer_right - nearest_right < close_fraction * cell.w:
            right = outer_right
        if nearest_top - outer_top < close_fraction * cell.h:
            top = outer_top
        if outer_bottom - nearest_bottom < close_fraction * cell.h:
            bottom = outer_bottom

    padding = max(2, int(round(min(page_h, page_w) * 0.0015)))
    left = max(cell.x, left - padding)
    top = max(cell.y, top - padding)
    right = min(cell.x2, right + padding)
    bottom = min(cell.y2, bottom + padding)

    refined = Box(
        int(round(left)),
        int(round(top)),
        max(1, int(round(right - left))),
        max(1, int(round(bottom - top))),
    )
    return refined.clipped(page_w, page_h)


def detect_photo_boxes(image: np.ndarray) -> tuple[list[Box], DetectionContext]:
    context = build_context(image)
    cells = partition_page(context)
    page_h, page_w = image.shape[:2]
    min_side = max(120, int(round(min(page_h, page_w) * 0.05)))
    boxes = []
    for cell in cells:
        box = refine_cell(context, cell)
        if box is not None and box.w >= min_side and box.h >= min_side:
            boxes.append(box)
    return boxes, context


def map_box_to_native(box: Box, scale_x: float, scale_y: float) -> Box:
    x1 = int(round(box.x * scale_x))
    y1 = int(round(box.y * scale_y))
    x2 = int(round(box.x2 * scale_x))
    y2 = int(round(box.y2 * scale_y))
    return Box(x1, y1, max(1, x2 - x1), max(1, y2 - y1))


def likely_text_card(crop: np.ndarray) -> bool:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    white_fraction = float(((hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 205)).mean())
    colorful_fraction = float((hsv[:, :, 1] > 35).mean())
    content_fraction = float(((hsv[:, :, 1] > 22) | (hsv[:, :, 2] < 210)).mean())
    return (
        white_fraction > 0.72
        and colorful_fraction < 0.06
        and content_fraction < 0.30
        and float(gray.std()) < 60.0
    )


def draw_qa(image: np.ndarray, boxes: Sequence[Box]) -> np.ndarray:
    qa = image.copy()
    line_width = max(3, int(round(min(image.shape[:2]) * 0.0025)))
    font_scale = max(0.8, min(image.shape[:2]) / 1200.0)
    text_width = max(2, int(round(line_width * 0.7)))
    for index, box in enumerate(boxes, 1):
        cv2.rectangle(
            qa,
            (box.x, box.y),
            (box.x2, box.y2),
            (0, 255, 0),
            line_width,
        )
        cv2.putText(
            qa,
            f"#{index}",
            (box.x + 12, box.y + int(45 * font_scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 255),
            text_width,
            cv2.LINE_AA,
        )
    return qa


def discover_pdfs(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise ValueError(f"Input file is not a PDF: {input_path}")
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(input_path)
    return sorted(path for path in input_path.iterdir() if path.suffix.lower() == ".pdf")


def process_pdf(
    pdf_path: Path,
    output_dir: Path,
    target_long_side: int,
    jpeg_quality: int,
) -> dict:
    stem = pdf_path.stem
    native = extract_page_image(pdf_path)
    detection_image, scale_x, scale_y = resize_for_detection(
        native, target_long_side=target_long_side
    )
    detection_boxes, _ = detect_photo_boxes(detection_image)

    by_pdf_dir = output_dir / "by_pdf" / stem
    all_photos_dir = output_dir / "all_photos"
    qa_dir = output_dir / "qa_previews"
    by_pdf_dir.mkdir(parents=True, exist_ok=True)
    all_photos_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    native_h, native_w = native.shape[:2]
    records: list[dict] = []
    for index, detection_box in enumerate(detection_boxes, 1):
        native_box = map_box_to_native(detection_box, scale_x, scale_y).clipped(
            native_w, native_h
        )
        crop = native[native_box.y : native_box.y2, native_box.x : native_box.x2]
        filename = f"{stem}_p{index:02d}.jpg"
        all_path = all_photos_dir / filename
        by_pdf_path = by_pdf_dir / filename
        parameters = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
        if not cv2.imwrite(str(all_path), crop, parameters):
            raise IOError(f"Could not write {all_path}")
        if not cv2.imwrite(str(by_pdf_path), crop, parameters):
            raise IOError(f"Could not write {by_pdf_path}")

        records.append(
            {
                "photo_id": f"{stem}_p{index:02d}",
                "detection_box": detection_box.to_dict(),
                "native_box": native_box.to_dict(),
                "file_path": str(by_pdf_path),
                "likely_text_card": likely_text_card(crop),
                "rotation_applied_deg": 0,
                "rotation_review_required": True,
            }
        )

    qa = draw_qa(detection_image, detection_boxes)
    qa_path = qa_dir / f"{stem}_qa.jpg"
    if not cv2.imwrite(
        str(qa_path), qa, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    ):
        raise IOError(f"Could not write {qa_path}")

    return {
        "pdf_name": pdf_path.name,
        "native_page_size": {"w": native_w, "h": native_h},
        "detection_page_size": {
            "w": detection_image.shape[1],
            "h": detection_image.shape[0],
        },
        "photos_extracted_count": len(records),
        "photos": records,
        "qa_preview_path": str(qa_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract individual physical photo prints from scanned album-page PDFs."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to a PDF file or a directory containing PDF files.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path to output directory.",
    )
    parser.add_argument(
        "--detection-long-side",
        type=int,
        default=3600,
        help="Normalized long-side resolution for detection (default: 3600).",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        choices=range(80, 101),
        metavar="80..100",
        help="JPEG quality for extracted crops (default: 95).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pdfs = discover_pdfs(args.input)
    if not pdfs:
        raise RuntimeError(f"No PDFs found under {args.input}")

    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    results: list[dict] = []
    total_photos = 0

    for index, pdf_path in enumerate(pdfs, 1):
        info = process_pdf(
            pdf_path,
            args.output,
            target_long_side=args.detection_long_side,
            jpeg_quality=args.jpeg_quality,
        )
        results.append(info)
        total_photos += info["photos_extracted_count"]
        print(
            f"[{index}/{len(pdfs)}] {pdf_path.name}: extracted {info['photos_extracted_count']} photos."
        )

    elapsed = time.time() - started
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_pdfs_processed": len(pdfs),
        "total_extracted_photos": total_photos,
        "execution_time_seconds": round(elapsed, 2),
        "results": results,
    }
    manifest_path = args.output / "extraction_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"\nExtraction complete! Extracted {total_photos} photos from {len(pdfs)} PDFs in {elapsed:.2f}s."
    )


if __name__ == "__main__":
    main()
