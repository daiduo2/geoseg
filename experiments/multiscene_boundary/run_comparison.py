"""Compare the existing crack geometry and P-spline on reviewed panels."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geoseg.api import SmoothingConfig, build_crack_boundary_graph, smooth_crack_boundary_graph

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORPUS = ROOT / "validation" / "curated"
SUITES = {
    "initial": ("newimage_p1", "paper22_fig5a", "paper22_fig6", "paper23_fault_guided"),
    "extension": ("newimage_p0", "newimage_p2", "ph01_page8_panel3", "paper23_fig7a"),
}
PANELS = SUITES["initial"] + SUITES["extension"]
EXACT = "#ffe36b"
SMOOTHED = "#39d9ff"
MARK_COLORS = {"add_point": "#ff5353", "pin_joint": "#ff5353", "inspect_input": "#e4a9ff", "keep": "#82e899"}


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sample_files(panel):
    return CORPUS / "images" / f"{panel}.jpg", CORPUS / "labels" / f"{panel}.npz"


def project(point, path, *, closed=False):
    """Return the closest point on a piecewise linear curve and its distance."""
    if closed:
        path = np.vstack((path, path[:1]))
    if len(path) == 1:
        return path[0], float(np.linalg.norm(point - path[0]))
    starts = path[:-1]
    steps = path[1:] - starts
    denominator = np.einsum("ij,ij->i", steps, steps)
    fraction = np.divide(
        np.einsum("ij,ij->i", point - starts, steps),
        denominator, out=np.zeros_like(denominator, dtype=float), where=denominator > 0,
    )
    closest = starts + np.clip(fraction, 0, 1)[:, None] * steps
    best = int(np.argmin(np.sum((closest - point) ** 2, axis=1)))
    return closest[best], float(np.linalg.norm(closest[best] - point))


def point_list(point):
    return np.round(point, 3).tolist()


def measure_junctions(graph, fitted, labels):
    touching = defaultdict(set)
    by_id = {item.segment.id: item for item in fitted.segments}
    for segment in graph.segments:
        for crack_id in segment.crack_ids:
            edge = graph.cracks[crack_id]
            touching[edge.v0].add(segment.id)
            touching[edge.v1].add(segment.id)
    h, w = labels.shape
    found = []
    for vertex_id, incident in touching.items():
        vertex = graph.vertices[vertex_id]
        x, y = vertex.x, vertex.y
        if not (0 < x < w and 0 < y < h):
            continue
        materials = sorted(np.unique(labels[y - 1:y + 1, x - 1:x + 1]).tolist())
        if len(materials) < 3:
            continue
        branches = []
        for segment_id in sorted(incident):
            item = by_id[segment_id]
            nearest, distance = project(np.array([x, y]), item.points, closed=item.segment.closed)
            branches.append({
                "id": segment_id, "pair": item.segment.labels_pair,
                "is_segment_endpoint": vertex_id in (item.segment.start_vertex, item.segment.end_vertex),
                "distance_px": round(distance, 4), "nearest_xy": point_list(nearest),
            })
        found.append({"xy": [x, y], "labels": materials, "branches": branches,
                      "max_departure_px": max(b["distance_px"] for b in branches)})
    return sorted(found, key=lambda j: (-j["max_departure_px"], j["xy"]))


def draw_paths(image, rows, curves, box, scale, color, width):
    x0, y0, x1, y1 = box
    pen = ImageDraw.Draw(image)
    for row in rows:
        if row["kind"] != "interface":
            continue
        points = curves[row["id"]]
        if len(points) < 2:
            continue
        low, high = points.min(0), points.max(0)
        if high[0] < x0 or low[0] > x1 or high[1] < y0 or low[1] > y1:
            continue
        if row["closed"]:
            points = np.vstack((points, points[:1]))
        xy = (points - [x0, y0]) * scale - 0.5
        pen.line([tuple(point) for point in xy], fill=color, width=width)


def comparison(source, rows, exact, smooth, *, box=None, marks=(), width=1040, title=""):
    box = box or (0, 0, *source.size)
    crop = source.crop(box)
    height = max(1, round(crop.height * width / crop.width))
    size = (width, height)
    scale = (width / crop.width, height / crop.height)
    original = crop.resize(size, Image.Resampling.NEAREST if width > crop.width else Image.Resampling.LANCZOS)
    exact_tile, smooth_tile, both = (original.copy() for _ in range(3))
    draw_paths(exact_tile, rows, exact, box, scale, EXACT, 2)
    draw_paths(smooth_tile, rows, smooth, box, scale, SMOOTHED, 2)
    draw_paths(both, rows, exact, box, scale, EXACT, 5)
    draw_paths(both, rows, smooth, box, scale, SMOOTHED, 2)
    for tile in (original, both):
        pen = ImageDraw.Draw(tile)
        for mark in marks:
            mx, my = (np.array(mark["xy"]) - box[:2]) * scale - 0.5
            if not (0 <= mx < width and 0 <= my < height):
                continue
            color = MARK_COLORS[mark["action"]]
            pen.ellipse((mx - 9, my - 9, mx + 9, my + 9), outline=color, width=3)
            if "reference_xy" in mark:
                rx, ry = (np.array(mark["reference_xy"]) - box[:2]) * scale - 0.5
                pen.line(((mx, my), (rx, ry)), fill=color, width=2)
                pen.line(((rx - 6, ry), (rx + 6, ry)), fill=color, width=2)
                pen.line(((rx, ry - 6), (rx, ry + 6)), fill=color, width=2)
            pen.text((min(mx + 12, width - 72), max(my - 25, 0)), mark["id"],
                     font=ImageFont.load_default(size=19), fill=color, stroke_width=2, stroke_fill="#16181c")
    board = Image.new("RGB", (2 * width + 22, 2 * (height + 31) + 34), "#101318")
    pen = ImageDraw.Draw(board)
    pen.text((10, 6), title, font=ImageFont.load_default(size=19), fill="#f3f5f7")
    for i, (name, tile) in enumerate(zip(
        ("Source", "Exact boundaries", "Smoothed boundaries", "Exact (yellow) + smoothed (cyan)"),
        (original, exact_tile, smooth_tile, both),
    )):
        x = (i % 2) * (width + 12) + 5
        y = (i // 2) * (height + 31) + 30
        pen.text((x, y + 2), name, font=ImageFont.load_default(size=17), fill="#f3f5f7")
        board.paste(tile, (x, y + 24))
    return board


def run(panel, out, labels_path=None, image_path=None):
    raw_path, curated_labels = sample_files(panel)
    image_path = image_path or raw_path
    labels_path = curated_labels if labels_path is None else labels_path.resolve()
    source = Image.open(image_path).convert("RGB")
    with np.load(labels_path) as data:
        labels = data["labels"]
    if source.size != labels.shape[::-1]:
        raise ValueError(f"{panel} labels do not align with source")
    graph = build_crack_boundary_graph(labels)
    graph_errors = graph.validate()
    if graph_errors:
        raise ValueError(f"{panel}: {graph_errors}")
    config = SmoothingConfig()
    fitted = smooth_crack_boundary_graph(graph, config)
    validity = fitted.validate()
    exact = {seg.id: seg.vertices for seg in graph.segments}
    smooth = {item.segment.id: item.points for item in fitted.segments}
    rows = [{
        "id": item.segment.id, "pair": item.segment.labels_pair, "kind": item.segment.kind,
        "closed": item.segment.closed, "status": item.status,
        "length_px": round(item.segment.length, 3),
        "max_displacement_px": round(item.max_displacement, 4),
    } for item in fitted.segments]
    junctions = measure_junctions(graph, fitted, labels)
    target = out / panel
    target.mkdir(parents=True)
    curves = {f"{name}_{i}": pts for name, data in (("exact", exact), ("smooth", smooth)) for i, pts in data.items()}
    np.savez_compressed(target / "curves.npz", **curves)
    dump(target / "metrics.json", {
        "panel": panel, "shape_hw": list(labels.shape),
        "inputs": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in (image_path, labels_path)},
        "config": asdict(config), "status_counts": dict(Counter(row["status"] for row in rows)),
        "current_validator": validity, "junctions": junctions, "segments": rows,
    })
    comparison(source, rows, exact, smooth, title=f"{panel} | Fixed P-spline, full panel").save(target / "comparison.png")
    print(panel, dict(Counter(row["status"] for row in rows)), "junctions", len(junctions),
          "max departure", junctions[0]["max_departure_px"] if junctions else 0, flush=True)


def vertical_sections(paths, x_positions):
    """Report crossings and width where a single thin body has two crossings."""
    sections = {}
    for x in x_positions:
        ys = []
        for path in paths:
            for a, b in zip(path[:-1], path[1:]):
                if min(a[0], b[0]) <= x < max(a[0], b[0]):
                    ys.append(a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0]))
        ys.sort()
        sections[str(x)] = {"crossings_y": point_list(np.array(ys)),
                            "width_px": round(float(ys[1] - ys[0]), 3) if len(ys) == 2 else None}
    return sections


def mark_panel(panel, out, marks, sections=None):
    target = out / panel
    metrics = json.loads((target / "metrics.json").read_text(encoding="utf-8"))
    image_path, = [ROOT / p for p in metrics["inputs"] if Path(p).suffix.lower() in (".jpg", ".png")]
    source = Image.open(image_path).convert("RGB")
    rows = metrics["segments"]
    with np.load(target / "curves.npz") as data:
        exact = {row["id"]: data[f"exact_{row['id']}"] for row in rows}
        smooth = {row["id"]: data[f"smooth_{row['id']}"] for row in rows}
    by_id = {row["id"]: row for row in rows}
    measured = []
    for mark in marks:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", mark["id"]):
            raise ValueError("Invalid mark ID")
        x0, y0, x1, y1 = mark["box"]
        if not (0 <= x0 < x1 <= source.width and 0 <= y0 < y1 <= source.height):
            raise ValueError(f"Crop for {mark['id']} is outside the source")
        distances = []
        for segment_id in mark.get("segments", []):
            row = by_id[segment_id]
            point = np.asarray(mark["xy"], dtype=float)
            previous, _ = project(point, exact[segment_id], closed=row["closed"])
            nearest, distance = project(previous, smooth[segment_id], closed=row["closed"])
            record = {"segment": segment_id, "pair": row["pair"],
                      "exact_xy": point_list(previous), "smooth_xy": point_list(nearest),
                      "exact_to_smooth_px": round(distance, 4)}
            if mark.get("inspect_repeats"):
                points, counts = np.unique(exact[segment_id], axis=0, return_counts=True)
                record["repeated_exact_vertices"] = points[counts > 1].tolist()
            distances.append(record)
        measured.append({**mark, "spot_distances": distances})
    report = {"marks": measured}
    if sections:
        report["thin_layer"] = {
            **sections,
            **{name: vertical_sections([curves[i] for i in sections["segments"]], sections["x_positions"])
               for name, curves in (("exact", exact), ("smoothed", smooth))},
        }
    dump(target / "review_metrics.json", report)
    comparison(source, rows, exact, smooth, marks=marks, title=f"{panel} | Reviewed locations").save(target / "review.png")
    for mark in marks:
        comparison(source, rows, exact, smooth, box=tuple(mark["box"]), marks=[mark],
                   width=536, title=f"{panel} | {mark['id']} | {mark['action']}").save(target / f"{mark['id']}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--historical-input", action="store_true",
                        help="Replay historical curated geometry with a raw JPG overlay")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--panel", choices=PANELS)
    selection.add_argument("--suite", choices=SUITES, default="initial")
    parser.add_argument("--marks", type=Path)
    parser.add_argument("--labels", type=Path, help="Compare a candidate label file for a single --panel")
    args = parser.parse_args()
    if args.marks is None and not args.historical_input:
        parser.error("Use run_denoised.py for the current suite, or --historical-input for a historical replay")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        parser.error("invalid run ID")
    if args.labels is not None and (args.panel is None or args.marks is not None):
        parser.error("--labels requires --panel and a new comparison run")
    out = HERE / "runs" / args.run_id
    review = json.loads(args.marks.read_text(encoding="utf-8")) if args.marks else None
    for panel in (args.panel,) if args.panel else SUITES[args.suite]:
        if review is not None:
            mark_panel(panel, out, review["panels"][panel], review.get("thin_sections", {}).get(panel))
        else:
            if (out / panel).exists():
                parser.error(f"{out / panel} already exists")
            run(panel, out, args.labels)


if __name__ == "__main__":
    main()
