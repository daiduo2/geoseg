"""Tests for constrained P-spline smoothing on crack-boundary segments."""

from __future__ import annotations

import numpy as np

from geoseg.modules.curve_editor.crack_boundary import build_crack_boundary_graph
from geoseg.modules.curve_editor.crack_smoothing import (
    SmoothingConfig,
    _self_intersects,
    intersection_failures,
    smooth_crack_boundary_graph,
)


def _bands():
    labels = np.zeros((10, 12), dtype=np.int32)
    labels[:5] = 1
    labels[5:] = 2
    return labels


def test_interface_is_smoothed_and_domain_edges_are_exact():
    graph = build_crack_boundary_graph(_bands())
    result = smooth_crack_boundary_graph(graph)

    assert result.validate() == []
    interface = next(
        item for item in result.segments if item.segment.labels_pair == (1, 2)
    )
    domain = [
        item for item in result.segments if item.segment.kind == "domain_edge"
    ]
    assert interface.status == "ok"
    assert all(item.status == "domain_edge" for item in domain)
    assert np.allclose(interface.points[0], [0.0, 5.0])
    assert np.allclose(interface.points[-1], [12.0, 5.0])


def test_closed_interface_remains_closed_and_area_is_bounded():
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[5:15, 5:15] = 1
    graph = build_crack_boundary_graph(labels)
    result = smooth_crack_boundary_graph(graph)

    assert result.validate() == []
    interface = next(
        item for item in result.segments if item.segment.kind == "interface"
    )
    assert interface.segment.closed
    assert interface.status in {"ok", "fallback_constraint"}
    assert interface.area_change <= SmoothingConfig().area_tolerance
    assert not np.allclose(interface.points[0], interface.points[-1])


def test_short_interface_falls_back_without_dropping_segment():
    labels = np.zeros((2, 3), dtype=np.int32)
    labels[0, :] = 1
    labels[1, :] = 2
    graph = build_crack_boundary_graph(labels)
    result = smooth_crack_boundary_graph(graph)

    interface = next(
        item for item in result.segments if item.segment.kind == "interface"
    )
    assert interface.status in {"fallback_short", "ok"}
    assert len(result.segments) == len(graph.segments)
    assert result.validate() == []


def test_smoothing_is_deterministic():
    labels = _bands()
    first = smooth_crack_boundary_graph(build_crack_boundary_graph(labels))
    second = smooth_crack_boundary_graph(build_crack_boundary_graph(labels))

    assert [
        (item.segment.labels_pair, item.status, item.points.tolist())
        for item in first.segments
    ] == [
        (item.segment.labels_pair, item.status, item.points.tolist())
        for item in second.segments
    ]


def test_bowtie_polyline_is_rejected_as_self_intersection():
    points = np.array([[0.0, 0.0], [2.0, 2.0], [0.0, 2.0], [2.0, 0.0]])
    assert _self_intersects(points, closed=True)


def test_smoothed_graphs_have_no_intersection_failures_on_simple_cases():
    for labels in (_bands(), np.pad(np.ones((10, 10), dtype=np.int32), 5)):
        graph = build_crack_boundary_graph(labels)
        result = smooth_crack_boundary_graph(graph)
        assert intersection_failures(result, graph) == set()
