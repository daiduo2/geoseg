"""Constrained P-spline smoothing of crack-defined boundary segments.

Only ``interface`` segments are fitted.  ``domain_edge`` segments are kept as
straight polygon edges with fixed grid vertices.  Segment identity is never
changed: the smoother returns one result per input ``BoundarySegment`` and never
splits or drops a segment.

The fit is the same P-spline used in the Layer 2 experiments:

    min_c ||B c - y||² + λ (||D2 c||² + α3 ||D3 c||²)

with hard endpoint values for open segments and a periodic basis for closed
segments.  A displacement corridor, endpoint drift and closed-area check trigger
λ reduction, then exact-geometry fallback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree

from geoseg.modules.curve_editor.crack_boundary import (
    BoundarySegment,
    CrackBoundaryGraph,
)

Status = Literal[
    "ok",
    "domain_edge",
    "fallback_short",
    "fallback_branched",
    "fallback_constraint",
    "fallback_intersection",
]


@dataclass
class SmoothingConfig:
    degree: int = 3
    knot_spacing: float = 8.0
    alpha3: float = 0.25
    smoothing: float = 1.0
    corridor: float = 3.0
    area_tolerance: float = 0.02
    min_points: int = 4
    min_length: float = 6.0
    max_reductions: int = 6


@dataclass
class SmoothedSegment:
    segment: BoundarySegment
    points: np.ndarray
    status: Status
    smoothing_used: float | None
    max_displacement: float
    area_change: float = 0.0
    reason: str = ""


@dataclass
class SmoothedCrackGraph:
    graph: CrackBoundaryGraph
    segments: list[SmoothedSegment]

    def points_for_pair(self, a: int, b: int) -> list[np.ndarray]:
        pair = tuple(sorted((a, b)))
        return [
            item.points
            for item in self.segments
            if item.segment.labels_pair == pair
        ]

    def intersection_failures(self) -> set[int]:
        return intersection_failures(self, self.graph)

    def to_mask(self) -> np.ndarray:
        h, w = self.graph.shape
        image = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(image)
        for item in self.segments:
            points = [(float(x), float(y)) for x, y in item.points]
            if len(points) < 2:
                continue
            if item.segment.closed:
                points.append(points[0])
            draw.line(points, fill=255, width=1)
        return np.asarray(image) > 0

    def validate(self) -> list[str]:
        problems: list[str] = []
        if [item.segment.id for item in self.segments] != list(
            range(len(self.graph.segments))
        ):
            problems.append("smoothed segments do not cover graph segments")
        for segment_id in sorted(self.intersection_failures()):
            problems.append(f"segment {segment_id}: self/cross intersection")
        for item in self.segments:
            segment = item.segment
            if len(item.points) < 2:
                problems.append(f"segment {segment.id}: fewer than two points")
            if segment.closed:
                if not np.allclose(item.points[0], item.points[-1]):
                    # A closed polyline may be stored without a duplicate.
                    pass
            elif segment.start_vertex is not None and segment.end_vertex is not None:
                start = np.asarray(
                    [self.graph.vertices[segment.start_vertex].x,
                     self.graph.vertices[segment.start_vertex].y],
                    dtype=float,
                )
                end = np.asarray(
                    [self.graph.vertices[segment.end_vertex].x,
                     self.graph.vertices[segment.end_vertex].y],
                    dtype=float,
                )
                if np.linalg.norm(item.points[0] - start) > 1e-6:
                    problems.append(f"segment {segment.id}: start endpoint moved")
                if np.linalg.norm(item.points[-1] - end) > 1e-6:
                    problems.append(f"segment {segment.id}: end endpoint moved")
        return problems


def _resample(points: np.ndarray, closed: bool, n: int) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return points
    dense = np.vstack([points, points[:1]]) if closed else points
    diffs = np.diff(dense, axis=0)
    cumulative = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
    total = float(cumulative[-1])
    if total <= 0:
        return points
    targets = np.linspace(0.0, total, max(2, n), endpoint=not closed)
    return np.column_stack(
        [
            np.interp(targets, cumulative, dense[:, 0]),
            np.interp(targets, cumulative, dense[:, 1]),
        ]
    )


def _arc_length(points: np.ndarray, closed: bool) -> float:
    dense = np.vstack([points, points[:1]]) if closed else points
    return float(np.hypot(*np.diff(dense, axis=0).T).sum()) if len(dense) > 1 else 0.0


def _difference_matrix(n: int, order: int, periodic: bool) -> np.ndarray:
    rows = n if periodic else max(0, n - order)
    out = np.zeros((rows, n), dtype=float)
    coeffs = [(-1) ** k * math.comb(order, k) for k in range(order + 1)]
    for i in range(rows):
        for k, coeff in enumerate(coeffs):
            j = (i + k) % n if periodic else i + k
            out[i, j] += coeff
    return out


def _penalty_matrix(n: int, periodic: bool, alpha3: float) -> np.ndarray:
    d2 = _difference_matrix(n, 2, periodic)
    d3 = _difference_matrix(n, 3, periodic)
    return d2.T @ d2 + alpha3 * (d3.T @ d3)


def _open_basis(u: np.ndarray, length: float, degree: int, spacing: float) -> np.ndarray:
    n_segments = max(1, int(math.ceil(length / spacing)))
    interior = np.linspace(0.0, length, n_segments + 1)[1:-1]
    knots = np.concatenate(
        [np.full(degree + 1, 0.0), interior, np.full(degree + 1, float(length))]
    )
    return BSpline.design_matrix(np.clip(u, 0.0, length), knots, degree).toarray()


def _closed_basis(u: np.ndarray, length: float, degree: int, spacing: float) -> np.ndarray:
    n_coef = max(degree + 1, int(round(length / spacing)))
    step = length / n_coef
    n_extended = n_coef + degree
    knots = (np.arange(n_extended + degree + 1) - degree) * step
    extended = BSpline.design_matrix(u, knots, degree).toarray()
    basis = np.zeros((len(u), n_coef), dtype=float)
    for j in range(n_extended):
        basis[:, j % n_coef] += extended[:, j]
    return basis


def _fit(points: np.ndarray, closed: bool, cfg: SmoothingConfig, lam: float) -> np.ndarray:
    length = _arc_length(points, closed)
    if length <= 0:
        return points.copy()
    n_data = max(8, int(round(length)))
    dense = _resample(points, closed, n_data)
    u = np.linspace(0.0, length, len(dense), endpoint=not closed)
    basis = (
        _closed_basis(u, length, cfg.degree, cfg.knot_spacing)
        if closed
        else _open_basis(u, length, cfg.degree, cfg.knot_spacing)
    )
    n_coef = basis.shape[1]
    penalty = _penalty_matrix(n_coef, closed, cfg.alpha3)
    bt_b = basis.T @ basis
    bt_y = basis.T @ dense

    if closed:
        coeffs = np.linalg.solve(bt_b + lam * penalty, bt_y)
    else:
        fixed = np.array([0, n_coef - 1], dtype=int)
        free = np.arange(1, n_coef - 1)
        fixed_values = np.vstack([dense[0], dense[-1]])
        matrix = bt_b[np.ix_(free, free)] + lam * penalty[np.ix_(free, free)]
        rhs = (
            bt_y[free]
            - bt_b[np.ix_(free, fixed)] @ fixed_values
            - lam * penalty[np.ix_(free, fixed)] @ fixed_values
        )
        free_values = np.linalg.solve(matrix, rhs)
        coeffs = np.zeros((n_coef, 2), dtype=float)
        coeffs[free] = free_values
        coeffs[fixed] = fixed_values

    sampled = basis @ coeffs
    if not closed:
        sampled[0] = dense[0]
        sampled[-1] = dense[-1]
    return sampled


def _area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _max_displacement(candidate: np.ndarray, exact: np.ndarray) -> float:
    if len(candidate) == 0 or len(exact) == 0:
        return 0.0
    tree = cKDTree(exact)
    distances, _ = tree.query(candidate, k=1)
    return float(np.max(distances))


def _polyline_segments(points: np.ndarray, closed: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return []
    pairs = [(points[i], points[i + 1]) for i in range(len(points) - 1)]
    if closed and len(points) > 2:
        pairs.append((points[-1], points[0]))
    return pairs


def _segment_intersection(a, b, c, d) -> np.ndarray | None:
    r = b - a
    s = d - c
    denominator = r[0] * s[1] - r[1] * s[0]
    if abs(denominator) < 1e-12:
        return None
    qp = c - a
    t = (qp[0] * s[1] - qp[1] * s[0]) / denominator
    u = (qp[0] * r[1] - qp[1] * r[0]) / denominator
    if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
        return a + t * r
    return None


def _bbox(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])


def _bbox_overlap(first, second) -> bool:
    return not (
        first[2] < second[0]
        or second[2] < first[0]
        or first[3] < second[1]
        or second[3] < first[1]
    )


def _self_intersects(points: np.ndarray, closed: bool) -> bool:
    segments = _polyline_segments(points, closed)
    boxes = [_bbox(a, b) for a, b in segments]
    n = len(segments)
    for i in range(n):
        for j in range(i + 2, n):
            if closed and i == 0 and j == n - 1:
                continue
            if not _bbox_overlap(boxes[i], boxes[j]):
                continue
            if _segment_intersection(*segments[i], *segments[j]) is not None:
                return True
    return False


def _near_any(point: np.ndarray, coordinates: list[np.ndarray], tolerance: float = 1.5) -> bool:
    return any(float(np.linalg.norm(point - coordinate)) <= tolerance for coordinate in coordinates)


def intersection_failures(
    smoothed: SmoothedCrackGraph,
    graph: CrackBoundaryGraph,
) -> set[int]:
    """Return segment IDs that self-intersect or cross a non-adjacent segment.

    Intersections at a graph vertex shared by the two segments are expected
    (a junction) and are ignored.  Everything else is a geometry failure.
    """
    failures: set[int] = set()
    for item in smoothed.segments:
        if _self_intersects(item.points, item.segment.closed):
            failures.add(item.segment.id)

    items = smoothed.segments
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            points_a = _polyline_segments(items[i].points, items[i].segment.closed)
            points_b = _polyline_segments(items[j].points, items[j].segment.closed)
            shared_ids = {
                vertex_id
                for vertex_id in (
                    items[i].segment.start_vertex,
                    items[i].segment.end_vertex,
                )
                if vertex_id is not None
                and vertex_id in {
                    items[j].segment.start_vertex,
                    items[j].segment.end_vertex,
                }
            }
            shared = [
                np.array([graph.vertices[vertex_id].x, graph.vertices[vertex_id].y], dtype=float)
                for vertex_id in shared_ids
            ]
            boxes_a = [_bbox(a, b) for a, b in points_a]
            boxes_b = [_bbox(a, b) for a, b in points_b]
            crossed = False
            for k, (a, b) in enumerate(points_a):
                for m, (c, d) in enumerate(points_b):
                    if not _bbox_overlap(boxes_a[k], boxes_b[m]):
                        continue
                    point = _segment_intersection(a, b, c, d)
                    if point is not None and not _near_any(point, shared):
                        crossed = True
                        break
                if crossed:
                    break
            if crossed:
                failures.add(items[i].segment.id)
                failures.add(items[j].segment.id)
    return failures


def _fit_segment(segment: BoundarySegment, cfg: SmoothingConfig) -> SmoothedSegment:
    if segment.kind == "domain_edge":
        return SmoothedSegment(
            segment=segment,
            points=segment.vertices.copy(),
            status="domain_edge",
            smoothing_used=None,
            max_displacement=0.0,
        )
    if segment.branched:
        return SmoothedSegment(
            segment=segment,
            points=segment.vertices.copy(),
            status="fallback_branched",
            smoothing_used=None,
            max_displacement=0.0,
        )
    if len(segment.vertices) < cfg.min_points or segment.length < cfg.min_length:
        return SmoothedSegment(
            segment=segment,
            points=segment.vertices.copy(),
            status="fallback_short",
            smoothing_used=None,
            max_displacement=0.0,
        )

    exact = np.asarray(segment.vertices, dtype=float)
    area_exact = _area(exact) if segment.closed else 0.0
    lam = float(cfg.smoothing)
    for attempt in range(cfg.max_reductions + 1):
        try:
            candidate = _fit(exact, segment.closed, cfg, lam)
        except Exception:
            candidate = None
        if candidate is not None:
            displacement = _max_displacement(candidate, exact)
            area = _area(candidate) if segment.closed else 0.0
            area_change = abs(area - area_exact) / max(area_exact, 1e-9)
            if displacement <= cfg.corridor and (
                not segment.closed or area_change <= cfg.area_tolerance
            ):
                return SmoothedSegment(
                    segment=segment,
                    points=candidate,
                    status="ok",
                    smoothing_used=lam,
                    max_displacement=displacement,
                    area_change=area_change,
                )
        if attempt < cfg.max_reductions:
            lam *= 0.5
    return SmoothedSegment(
        segment=segment,
        points=exact,
        status="fallback_constraint",
        smoothing_used=lam,
        max_displacement=_max_displacement(exact, exact),
        area_change=0.0,
    )


def smooth_crack_boundary_graph(
    graph: CrackBoundaryGraph,
    config: SmoothingConfig | None = None,
) -> SmoothedCrackGraph:
    """Smooth every interface segment; keep domain edges and failed fits exact.

    After the per-segment corridor/area checks, all smoothed segments are
    checked for self-intersections and cross-intersections.  A failing
    interface segment is returned to its exact crack polyline; domain edges are
    never changed.
    """
    config = config or SmoothingConfig()
    result = SmoothedCrackGraph(
        graph=graph,
        segments=[_fit_segment(segment, config) for segment in graph.segments],
    )
    for _ in range(2):
        failures = intersection_failures(result, graph)
        if not failures:
            break
        for index, item in enumerate(result.segments):
            if item.segment.id in failures and item.segment.kind != "domain_edge":
                result.segments[index] = SmoothedSegment(
                    segment=item.segment,
                    points=item.segment.vertices.copy(),
                    status="fallback_intersection",
                    smoothing_used=item.smoothing_used,
                    max_displacement=0.0,
                    area_change=0.0,
                    reason="self/cross intersection after smoothing",
                )
    if intersection_failures(result, graph):
        for index, item in enumerate(result.segments):
            if item.segment.kind != "domain_edge":
                result.segments[index] = SmoothedSegment(
                    segment=item.segment,
                    points=item.segment.vertices.copy(),
                    status="fallback_intersection",
                    smoothing_used=item.smoothing_used,
                    max_displacement=0.0,
                    area_change=0.0,
                    reason="intersections remain after fallback",
                )
    return result


__all__ = [
    "SmoothingConfig",
    "SmoothedCrackGraph",
    "SmoothedSegment",
    "Status",
    "intersection_failures",
    "smooth_crack_boundary_graph",
]
