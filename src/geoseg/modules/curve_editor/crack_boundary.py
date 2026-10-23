"""Crack-edge boundary graph for a label partition.

The boundary is represented on the grid-cell complex:

- pixels are 2-cells;
- the shared edge between two 4-neighbour pixels is a crack (1-cell);
- grid corners are vertices (0-cell).

A crack exists exactly when its two incident labels differ, so every crack has
a well-defined unordered label pair.  The segment identity is therefore

    (min(a, b), max(a, b), connected_component_index)

and does not depend on skeleton branching or on how a multi-region junction is
cut.  The image exterior is the virtual label ``OUTSIDE``; its cracks are the
outer rectangle.

A segment whose crack component branches at a vertex is kept as one component
and flagged ``branched``.  This deliberately postpones the hard geometry of
multi-region junctions instead of inventing an arbitrary split.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw

OUTSIDE = -1
EdgeKind = Literal["interface", "domain_edge"]


@dataclass(frozen=True)
class CrackVertex:
    id: int
    x: int
    y: int


@dataclass(frozen=True)
class CrackEdge:
    id: int
    v0: int
    v1: int
    left_label: int
    right_label: int

    @property
    def labels_pair(self) -> tuple[int, int]:
        return tuple(sorted((self.left_label, self.right_label)))

    @property
    def kind(self) -> EdgeKind:
        return "domain_edge" if OUTSIDE in (self.left_label, self.right_label) else "interface"


@dataclass
class BoundarySegment:
    id: int
    labels_pair: tuple[int, int]
    component_index: int
    vertices: np.ndarray  # ordered (x, y) grid corners
    crack_ids: tuple[int, ...]
    closed: bool
    start_vertex: int | None
    end_vertex: int | None
    branched: bool
    length: float

    @property
    def kind(self) -> EdgeKind:
        return "domain_edge" if OUTSIDE in self.labels_pair else "interface"


@dataclass
class CrackBoundaryGraph:
    shape: tuple[int, int]
    vertices: list[CrackVertex]
    cracks: list[CrackEdge]
    segments: list[BoundarySegment]
    outside_label: int = OUTSIDE

    def segments_for_pair(self, a: int, b: int) -> list[BoundarySegment]:
        pair = tuple(sorted((a, b)))
        return [segment for segment in self.segments if segment.labels_pair == pair]

    def to_mask(self) -> np.ndarray:
        """Rasterize crack lines into the original H×W pixel grid (display only)."""
        h, w = self.shape
        image = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(image)
        for crack in self.cracks:
            a = self.vertices[crack.v0]
            b = self.vertices[crack.v1]
            x0, y0 = min(a.x, w - 1), min(a.y, h - 1)
            x1, y1 = min(b.x, w - 1), min(b.y, h - 1)
            draw.line([(x0, y0), (x1, y1)], fill=255, width=1)
        return np.asarray(image) > 0

    def validate(self) -> list[str]:
        problems: list[str] = []
        if [vertex.id for vertex in self.vertices] != list(range(len(self.vertices))):
            problems.append("vertex IDs are not contiguous")
        for crack in self.cracks:
            if not (0 <= crack.v0 < len(self.vertices) and 0 <= crack.v1 < len(self.vertices)):
                problems.append(f"crack {crack.id}: unknown endpoint")
            if crack.labels_pair[0] == crack.labels_pair[1]:
                problems.append(f"crack {crack.id}: both sides have the same label")
            if crack.kind == "domain_edge" and OUTSIDE not in (crack.left_label, crack.right_label):
                problems.append(f"crack {crack.id}: domain edge without OUTSIDE")
        seen_cracks: set[int] = set()
        for segment in self.segments:
            if segment.closed:
                if segment.start_vertex is not None or segment.end_vertex is not None:
                    problems.append(f"segment {segment.id}: closed segment has endpoints")
            else:
                if segment.start_vertex is None or segment.end_vertex is None:
                    problems.append(f"segment {segment.id}: open segment is missing an endpoint")
            if segment.start_vertex is not None and not 0 <= segment.start_vertex < len(self.vertices):
                problems.append(f"segment {segment.id}: unknown start vertex")
            if segment.end_vertex is not None and not 0 <= segment.end_vertex < len(self.vertices):
                problems.append(f"segment {segment.id}: unknown end vertex")
            for crack_id in segment.crack_ids:
                if not 0 <= crack_id < len(self.cracks):
                    problems.append(f"segment {segment.id}: unknown crack {crack_id}")
                    continue
                if self.cracks[crack_id].labels_pair != segment.labels_pair:
                    problems.append(f"segment {segment.id}: crack pair mismatch")
                seen_cracks.add(crack_id)
            if segment.kind == "interface" and any(
                crack.labels_pair[0] == OUTSIDE
                for crack in (self.cracks[i] for i in segment.crack_ids if 0 <= i < len(self.cracks))
            ):
                problems.append(f"segment {segment.id}: OUTSIDE in interface")
        if len(seen_cracks) != len(self.cracks):
            problems.append(
                f"cracks not covered exactly once: {len(seen_cracks)}/{len(self.cracks)}"
            )
        return problems


def _vertex_map(cracks: list[tuple[tuple[int, int], tuple[int, int], int, int]]) -> tuple[list[CrackVertex], dict[tuple[int, int], int]]:
    points = sorted(
        {point for v0, v1, _, _ in cracks for point in (v0, v1)},
        key=lambda point: (point[1], point[0]),
    )
    vertices = [CrackVertex(id=index, x=x, y=y) for index, (x, y) in enumerate(points)]
    lookup = {(vertex.x, vertex.y): vertex.id for vertex in vertices}
    return vertices, lookup


def _build_vertices(crack_specs: list[tuple[tuple[int, int], tuple[int, int], int, int]]):
    vertices, lookup = _vertex_map(crack_specs)
    cracks: list[CrackEdge] = []
    normalized: list[tuple[int, int, int, int]] = []
    for v0, v1, left, right in crack_specs:
        a = lookup[v0]
        b = lookup[v1]
        if (vertices[a].y, vertices[a].x) > (vertices[b].y, vertices[b].x):
            a, b = b, a
            left, right = right, left
        normalized.append((a, b, left, right))
    normalized.sort(key=lambda item: (item[0], item[1], min(item[2], item[3]), max(item[2], item[3])))
    for index, (a, b, left, right) in enumerate(normalized):
        cracks.append(CrackEdge(id=index, v0=a, v1=b, left_label=left, right_label=right))
    return vertices, cracks


def _components(crack_ids: list[int], cracks: list[CrackEdge]) -> list[list[int]]:
    by_vertex: dict[int, list[int]] = {}
    for crack_id in crack_ids:
        crack = cracks[crack_id]
        by_vertex.setdefault(crack.v0, []).append(crack_id)
        by_vertex.setdefault(crack.v1, []).append(crack_id)
    remaining = set(crack_ids)
    components: list[list[int]] = []
    while remaining:
        seed = min(remaining)
        stack = [seed]
        remaining.remove(seed)
        component: list[int] = []
        while stack:
            crack_id = stack.pop()
            component.append(crack_id)
            crack = cracks[crack_id]
            for node in (crack.v0, crack.v1):
                for neighbour in by_vertex[node]:
                    if neighbour in remaining:
                        remaining.remove(neighbour)
                        stack.append(neighbour)
        components.append(sorted(component))
    components.sort(key=lambda component: min(component))
    return components


def _order_component(
    component: list[int],
    cracks: list[CrackEdge],
    vertices: list[CrackVertex],
) -> tuple[np.ndarray, tuple[int, ...], bool, int | None, int | None, bool]:
    incident: dict[int, list[int]] = {}
    for crack_id in component:
        crack = cracks[crack_id]
        incident.setdefault(crack.v0, []).append(crack_id)
        incident.setdefault(crack.v1, []).append(crack_id)
    degrees = {node: len(ids) for node, ids in incident.items()}
    closed_component = all(degree == 2 for degree in degrees.values())
    bounded = sorted(node for node, degree in degrees.items() if degree == 1)
    start = bounded[0] if bounded else min(degrees)
    current = start
    used: set[int] = set()
    ordered: list[int] = []
    points: list[tuple[int, int]] = [(vertices[start].x, vertices[start].y)]
    branched = any(degree > 2 for degree in degrees.values())

    while True:
        options = [crack_id for crack_id in incident.get(current, []) if crack_id not in used]
        if not options:
            break
        crack_id = min(
            options,
            key=lambda item: (
                vertices[cracks[item].v1 if cracks[item].v0 == current else cracks[item].v0].y,
                vertices[cracks[item].v1 if cracks[item].v0 == current else cracks[item].v0].x,
                item,
            ),
        )
        used.add(crack_id)
        ordered.append(crack_id)
        crack = cracks[crack_id]
        nxt = crack.v1 if crack.v0 == current else crack.v0
        points.append((vertices[nxt].x, vertices[nxt].y))
        current = nxt
        if closed_component and current == start:
            break
        if len(used) == len(component):
            break

    closed = closed_component and current == start and len(used) == len(component)
    if closed:
        points = points[:-1]
        start_vertex = None
        end_vertex = None
    else:
        start_vertex = start
        end_vertex = current
    return (
        np.asarray(points, dtype=float),
        tuple(ordered),
        closed,
        start_vertex,
        end_vertex,
        branched,
    )


def build_crack_boundary_graph(labels: np.ndarray) -> CrackBoundaryGraph:
    """Build the crack-edge graph and pair-defined boundary segments."""
    labels = np.asarray(labels, dtype=np.int32)
    if labels.ndim != 2:
        raise ValueError(f"labels must be 2-D, got shape {labels.shape}")
    if (labels < 0).any():
        raise ValueError("labels must be non-negative; OUTSIDE is added internally")
    h, w = labels.shape
    specs: list[tuple[tuple[int, int], tuple[int, int], int, int]] = []

    def add(v0: tuple[int, int], v1: tuple[int, int], left: int, right: int) -> None:
        if left != right:
            specs.append((v0, v1, int(left), int(right)))

    # Outer rectangle: label versus the virtual OUTSIDE face.
    for col in range(w):
        add((col, 0), (col + 1, 0), OUTSIDE, int(labels[0, col]))
        add((col, h), (col + 1, h), int(labels[h - 1, col]), OUTSIDE)
    for row in range(h):
        add((0, row), (0, row + 1), OUTSIDE, int(labels[row, 0]))
        add((w, row), (w, row + 1), int(labels[row, -1]), OUTSIDE)

    # Internal shared pixel edges.
    for row in range(h):
        for col in range(w - 1):
            left = int(labels[row, col])
            right = int(labels[row, col + 1])
            if left != right:
                add((col + 1, row), (col + 1, row + 1), left, right)
    for row in range(h - 1):
        for col in range(w):
            above = int(labels[row, col])
            below = int(labels[row + 1, col])
            if above != below:
                add((col, row + 1), (col + 1, row + 1), above, below)

    vertices, cracks = _build_vertices(specs)
    by_pair: dict[tuple[int, int], list[int]] = {}
    for crack in cracks:
        by_pair.setdefault(crack.labels_pair, []).append(crack.id)

    segments: list[BoundarySegment] = []
    for pair in sorted(by_pair):
        components = _components(by_pair[pair], cracks)
        for component_index, component in enumerate(components):
            points, ordered, closed, start, end, branched = _order_component(
                component, cracks, vertices
            )
            segments.append(
                BoundarySegment(
                    id=-1,
                    labels_pair=pair,
                    component_index=component_index,
                    vertices=points,
                    crack_ids=tuple(component),
                    closed=closed,
                    start_vertex=start,
                    end_vertex=end,
                    branched=branched,
                    length=0.0,
                )
            )
    segments.sort(
        key=lambda segment: (
            segment.labels_pair,
            segment.component_index,
            segment.closed,
            len(segment.crack_ids),
        )
    )
    for index, segment in enumerate(segments):
        segment.id = index
        dense = (
            np.vstack([segment.vertices, segment.vertices[:1]])
            if segment.closed and len(segment.vertices) > 1
            else segment.vertices
        )
        segment.length = (
            float(np.hypot(*np.diff(dense, axis=0).T).sum()) if len(dense) > 1 else 0.0
        )
    return CrackBoundaryGraph(
        shape=(h, w),
        vertices=vertices,
        cracks=cracks,
        segments=segments,
    )


__all__ = [
    "OUTSIDE",
    "BoundarySegment",
    "CrackBoundaryGraph",
    "CrackEdge",
    "CrackVertex",
    "EdgeKind",
    "build_crack_boundary_graph",
]
