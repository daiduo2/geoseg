"""Compare exact cracks and the existing fixed-config P-spline on two frozen crops.

Run with uv run --locked python experiments/multiscene_boundary/granularity/curve_audit.py.
Use --methods to process a subset as result.npz files arrive. Each JSON stands alone.
"""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from geoseg.api import SmoothingConfig, build_crack_boundary_graph, smooth_crack_boundary_graph

# Reuse the parent experiment's projection onto fitted polylines (including closed loops).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_comparison import measure_junctions  # noqa: E402


ROOT = Path(__file__).resolve().parents[1] / "runs" / "granularity_lab" / "v1"
UNIFORM = ("U04", "U08", "U16", "U32", "U64")
METHODS = (*UNIFORM, "M16", "M32", "freeze4_16_64", "adaptive16")
# Input pixel coordinates, half-open xyxy. Chosen on the clean raster and repair mask.
CASES = {
    "newimage_p1": ((116, 12, 148, 36), "Upper blue band, narrow cyan transition"),
    "newimage_p0": ((213, 100, 245, 124), "Edge of the dense cross repair on the pale tongue"),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audit_graph(labels, mask, config):
    graph = build_crack_boundary_graph(labels)
    exact_errors = graph.validate()
    fitted = smooth_crack_boundary_graph(graph, config)
    smooth_errors = fitted.validate()
    h, w = labels.shape
    records = []
    for item in fitted.segments:
        seg = item.segment
        sides = set()
        repaired_edges = 0
        # A branched component's ordered path need not visit every crack.
        for idx in seg.crack_ids:
            edge = graph.cracks[idx]
            a, b = graph.vertices[edge.v0], graph.vertices[edge.v1]
            for v in (a, b):
                if v.x == 0:
                    sides.add("left")
                if v.x == w:
                    sides.add("right")
                if v.y == 0:
                    sides.add("top")
                if v.y == h:
                    sides.add("bottom")
            if seg.kind == "interface":
                x, y = min(a.x, b.x), min(a.y, b.y)
                other_pixel = (y, x - 1) if a.x == b.x else (y - 1, x)
                repaired_edges += int(mask[y, x] or mask[other_pixel])
        short = len(seg.vertices) < config.min_points or seg.length < config.min_length
        records.append({
            "id": seg.id, "kind": seg.kind, "labels_pair": seg.labels_pair,
            "closed": seg.closed, "branched": seg.branched, "crop_sides": sorted(sides),
            "start_end_local_xy": None if seg.closed else seg.vertices[[0, -1]].tolist(),
            "cracks": len(seg.crack_ids), "ordered_length_px": seg.length,
            "short_interface": seg.kind == "interface" and short,
            "cracks_adjacent_to_repair": repaired_edges if seg.kind == "interface" else None,
            "status": item.status, "reason": item.reason or item.status,
            "smoothing_used": item.smoothing_used, "max_displacement_px": item.max_displacement,
        })
    interfaces = [r for r in records if r["kind"] == "interface"]
    junctions = []
    for point in measure_junctions(graph, fitted, labels):
        branches = point["branches"]
        junctions.append({
            "local_xy": point["xy"], "incident_segments": [b["id"] for b in branches],
            "segments_without_endpoint_here": [b["id"] for b in branches if not b["is_segment_endpoint"]],
            "max_departure_px": point["max_departure_px"],
        })
    return {
        "exact_validation_errors": exact_errors, "spline_validation_errors": smooth_errors,
        "interface_segments": len(interfaces), "crop_frame_segments": len(records) - len(interfaces),
        "interfaces_touching_crop": sum(bool(r["crop_sides"]) for r in interfaces),
        "interfaces_touching_repair": sum(r["cracks_adjacent_to_repair"] > 0 for r in interfaces),
        "short_interfaces": sum(r["short_interface"] for r in interfaces),
        "fallback_interfaces": sum(r["status"].startswith("fallback_") for r in interfaces),
        "interface_status_counts": dict(Counter(r["status"] for r in interfaces)),
        "internal_multilabel_junctions": len(junctions),
        "junctions_without_all_segment_endpoints": sum(
            bool(j["segments_without_endpoint_here"]) for j in junctions
        ),
        "junctions": junctions,
        "internal_cracks": sum(r["cracks"] for r in interfaces),
        # On a unit grid each crack contributes one pixel of arc length. A branched
        # component can retain all crack IDs but expose only a partial ordered path.
        "interfaces_with_partial_exact_path": sum(
            r["ordered_length_px"] < r["cracks"] for r in interfaces
        ),
        "segments": records,
    }


def run_case(root, panel, methods):
    box, landmark = CASES[panel]
    folder = root / panel
    x0, y0, x1, y1 = box
    crop = np.s_[y0:y1, x0:x1]
    with Image.open(folder / "input.png") as image:
        shape = image.height, image.width
        source = np.asarray(image.convert("RGB").crop(box))
    with Image.open(folder / "repair_mask.png") as image:
        if image.size != shape[::-1] or not (0 < x0 < x1 < image.width and 0 < y0 < y1 < image.height):
            raise ValueError(f"{panel}: mask or interior ROI incompatible with input {shape}")
        mask = np.asarray(image.convert("L").crop(box)) > 0
    if (panel == "newimage_p1" and mask.any()) or (panel == "newimage_p0" and not mask.any()):
        raise ValueError(f"{panel}: repair mask disagrees with the selected landmark")
    config = SmoothingConfig()
    context = {
        "panel": panel, "landmark": landmark, "roi_xyxy_half_open": box,
        "panel_shape_hw": shape, "repair_pixels": int(mask.sum()), "roi_pixels": mask.size,
        "input_sha256": digest(folder / "input.png"), "repair_sha256": digest(folder / "repair_mask.png"),
        "spline_config": asdict(config),
        "scope": "Fit on the crop. Domain edges are the artificial ROI frame. Interface counts "
                 "exclude the frame; touching interfaces may be truncated. IDs are local to one graph.",
    }
    output = root / "curve_audit" / panel
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    for method in methods:
        path = folder / method / "result.npz"
        with np.load(path, allow_pickle=False) as data:
            labels, rgb = data["labels"], data["rgb"]
            if labels.shape != shape or labels.dtype.kind not in "iu" or labels.min() < 1:
                raise ValueError(f"{path}: expected a positive integer label raster of shape {shape}")
            if rgb.shape != (*shape, 3) or rgb.dtype != np.uint8:
                raise ValueError(f"{path}: expected uint8 RGB reconstruction matching the input")
            local = labels[crop]
            # The crack builder casts to int32. Preserve larger source IDs via local remapping.
            ids, indices = np.unique(local, return_inverse=True)
            report = audit_graph(indices.reshape(local.shape) + 1, mask, config)
            for row in report["segments"]:
                row["labels_pair"] = [int(ids[i-1]) if i > 0 else i for i in row["labels_pair"]]
            residual = np.linalg.norm(rgb[crop].astype(float) - source, axis=2)
        report.update(context, method=method, result_sha256=digest(path),
                      local_labels=len(ids), mean_rgb_l2=float(residual.mean()))
        target = output / f"{method}.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(target)
        counts = report["interface_status_counts"]
        summary.append({
            "panel": panel, "method": method, "roi_xyxy": str(box), "repair_pixels": int(mask.sum()),
            "interfaces": report["interface_segments"], "fit_ok": counts.get("ok", 0),
            "short_interfaces": report["short_interfaces"], "fallback": report["fallback_interfaces"],
            **{key: counts.get(key, 0) for key in (
                "fallback_short", "fallback_branched", "fallback_constraint", "fallback_intersection"
            )},
            "touching_crop": report["interfaces_touching_crop"],
            "crop_frame_segments": report["crop_frame_segments"],
            "touching_repair": report["interfaces_touching_repair"],
            "partial_exact_path": report["interfaces_with_partial_exact_path"],
            "junctions": report["internal_multilabel_junctions"],
            "junctions_missing_endpoint": report["junctions_without_all_segment_endpoints"],
            "max_junction_departure_px": max((j["max_departure_px"] for j in report["junctions"]), default=None),
            "exact_errors": len(report["exact_validation_errors"]),
            "spline_errors": len(report["spline_validation_errors"]),
        })
        print(f"{panel} {method}: {report['interface_segments']} interfaces, "
              f"{report['fallback_interfaces']} fallback, "
              f"{len(report['spline_validation_errors'])} spline errors", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--panels", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    rows = []
    for panel in args.panels:
        rows.extend(run_case(args.root, panel, args.methods))
    if set(args.methods) == set(METHODS) and set(args.panels) == set(CASES):
        target = args.root / "curve_audit" / "summary.csv"
        tmp = target.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(target)


if __name__ == "__main__":
    main()
