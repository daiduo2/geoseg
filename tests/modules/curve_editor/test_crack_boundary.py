"""Tests for the crack-edge boundary graph and pair-defined segments."""

from __future__ import annotations

import numpy as np

from geoseg.modules.curve_editor.crack_boundary import (
    OUTSIDE,
    build_crack_boundary_graph,
)


def _bands():
    labels = np.zeros((10, 12), dtype=np.int32)
    labels[:5] = 1
    labels[5:] = 2
    return labels


def test_bands_have_one_interface_segment_and_two_outer_segments():
    graph = build_crack_boundary_graph(_bands())

    assert graph.validate() == []
    interfaces = [segment for segment in graph.segments if segment.kind == "interface"]
    domain = [segment for segment in graph.segments if segment.kind == "domain_edge"]
    assert len(interfaces) == 1
    assert interfaces[0].labels_pair == (1, 2)
    assert len(domain) == 2
    assert {segment.labels_pair for segment in domain} == {(OUTSIDE, 1), (OUTSIDE, 2)}
    assert interfaces[0].vertices[0].tolist() == [0.0, 5.0]
    assert interfaces[0].vertices[-1].tolist() == [12.0, 5.0]


def test_triple_junction_does_not_split_pair_segments():
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[:10, :10] = 1
    labels[:10, 10:] = 2
    labels[10:, :] = 3
    graph = build_crack_boundary_graph(labels)

    assert graph.validate() == []
    interfaces = [segment for segment in graph.segments if segment.kind == "interface"]
    assert len(interfaces) == 3
    assert {segment.labels_pair for segment in interfaces} == {(1, 2), (1, 3), (2, 3)}
    # All three interface segments meet at the central crack vertex.
    shared = set(range(len(graph.vertices)))
    for segment in interfaces:
        shared &= {
            segment.start_vertex,
            segment.end_vertex,
        }
    assert shared == {58}


def test_two_islands_with_the_same_pair_are_two_components():
    labels = np.zeros((30, 30), dtype=np.int32)
    labels[4:9, 4:9] = 1
    labels[20:25, 20:25] = 1
    graph = build_crack_boundary_graph(labels)

    assert graph.validate() == []
    islands = [
        segment
        for segment in graph.segments
        if segment.labels_pair == (0, 1) and segment.closed
    ]
    assert len(islands) == 2
    assert {segment.component_index for segment in islands} == {0, 1}


def test_closed_interface_and_outer_boundary_are_closed_segments():
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[5:15, 5:15] = 1
    graph = build_crack_boundary_graph(labels)

    assert graph.validate() == []
    interface = next(segment for segment in graph.segments if segment.kind == "interface")
    outer = next(
        segment
        for segment in graph.segments
        if segment.labels_pair == (OUTSIDE, 0)
    )
    assert interface.closed and interface.start_vertex is None
    assert outer.closed
    assert outer.length == 20.0 * 4.0


def test_segment_identity_is_deterministic():
    labels = _bands()
    first = build_crack_boundary_graph(labels)
    second = build_crack_boundary_graph(labels)

    assert [(v.x, v.y) for v in first.vertices] == [(v.x, v.y) for v in second.vertices]
    assert [
        (s.labels_pair, s.component_index, s.closed, s.crack_ids)
        for s in first.segments
    ] == [
        (s.labels_pair, s.component_index, s.closed, s.crack_ids)
        for s in second.segments
    ]
