"""Trace Fig. 5A, label the SVG faces, then compare with the delivered v6 model."""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial import cKDTree
import vtracer

from geoseg.api import boundary_union

from run_baseline import (
    CASES, COLORS, COMMON, CORPUS, HERE, PALETTE, adjacencies,
    boundary_distances, components, overlay, render, svg_stats,
)

SOURCE = CORPUS / "images" / "paper22_fig5a.jpg"
PREPROCESSED = HERE.parent / "local_boundary_evidence" / "preprocessed_input"
SOURCES = {
    "original": SOURCE,
    "text_fill": PREPROCESSED / "local_constant_fill.png",
    "denoised": PREPROCESSED / "shared_input.png",
}
V6 = HERE.parent / "junction_lens_20261119_v2" / "delivery_v6_final"
DENSITY = ["", "2.65", "2.81", "2.83", "2.85", "2.91", "3.01", "3.30", "3.50"]
TRACE_CONFIG = {**COMMON, **CASES["raw_spline"]}


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def face_raster(svg):
    root = ET.fromstring(svg)
    paths = root.findall("{http://www.w3.org/2000/svg}path")
    if not paths or len(root) != len(paths) or len(paths) >= 65536:
        raise ValueError("Expected a flat list of up to 65,535 VTracer paths")
    fills = []
    for index, path in enumerate(paths, start=1):
        fills.append(path.attrib["fill"])
        path.set("fill", f"#{index % 256:02x}{index // 256:02x}91")
    rgba = np.asarray(render(ET.tostring(root, encoding="unicode"), crisp=True))
    covered = rgba[..., 3] == 255
    if np.any(covered & (rgba[..., 2] != 145)):
        raise ValueError("SVG face raster contains an unexpected face color")
    ids = rgba[..., 0] + 256 * rgba[..., 1].astype(np.int32)
    ids[~covered] = 0
    return ids, fills


def write_faces(out, source, svg, owners, fills):
    rng = np.random.default_rng(20261206)
    palette = rng.integers(56, 239, size=(len(fills) + 1, 3), dtype=np.uint8)
    h, w = owners.shape
    scale = 3
    size = (w * scale, h * scale)
    sheet = Image.new("RGB", (size[0], (size[1] + 28) * 3), "white")
    for index, (title, panel) in enumerate([
        ("Input crop", source),
        ("Unlabeled SVG", render(svg).convert("RGB")),
        ("SVG face IDs (areas >= 40 px)", Image.fromarray(palette[owners])),
    ]):
        top = index * (size[1] + 28)
        ImageDraw.Draw(sheet).text((8, top + 4), title, fill="black", font_size=17)
        sheet.paste(panel.resize(size, Image.Resampling.NEAREST), (0, top + 28))

    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    with (out / "faces.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("path_id", "fill", "pixels", "inner_x", "inner_y", "left", "top", "right", "bottom"))
        for index, fill in enumerate(fills, start=1):
            mask = owners == index
            rows, cols = np.nonzero(mask)
            if not len(rows):
                writer.writerow((index, fill, 0))
                continue
            # The interior location is only a label anchor for the review image.
            row, col = np.unravel_index(ndimage.distance_transform_edt(mask).argmax(), mask.shape)
            writer.writerow((index, fill, len(rows), col, row, cols.min(), rows.min(),
                             cols.max(), rows.max()))
            if len(rows) >= 40:
                draw.text((col * scale, 2 * (size[1] + 28) + 28 + row * scale),
                          str(index), font=font, anchor="mm", fill="black",
                          stroke_width=2, stroke_fill="white")
    sheet.save(out / "face_review.png")


def trace(out, variant):
    source_path = SOURCES[variant]
    source = Image.open(source_path).convert("RGB")
    svg = vtracer.Config(**TRACE_CONFIG).convert_pixels(source.convert("RGBA").tobytes(), *source.size)
    owners, fills = face_raster(svg)
    if owners.shape != source.size[::-1]:
        raise ValueError("Trace is not registered to its input")
    out.mkdir(parents=True)
    (out / "raw.svg").write_text(svg, encoding="utf-8")
    np.savez_compressed(out / "faces.npz", owners=owners)
    write_faces(out, source, svg, owners, fills)
    write_json(out / "trace.json", {
        "source_variant": variant,
        "source_path": source_path.relative_to(HERE.parents[1]).as_posix(),
        "source_sha256": fingerprint(source_path), "svg_sha256": fingerprint(out / "raw.svg"),
        "versions": {pkg: version(pkg) for pkg in ("vtracer", "resvg-py", "geoseg")},
        "config": TRACE_CONFIG, "uncovered_face_pixels": int((owners == 0).sum()),
        **svg_stats(svg),
    })


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def assign_faces(owners, decisions):
    lookup = np.zeros(owners.max() + 1, dtype=np.int16)
    groups = decisions["material_faces"]
    if {int(key) for key in groups} != set(range(1, len(DENSITY))):
        raise ValueError("All observed material IDs need a reviewed path assignment")
    for material, faces in groups.items():
        if not faces:
            raise ValueError(f"Material {material} has no assigned face")
        for face in faces:
            if not 0 < face < len(lookup) or lookup[face] or not np.any(owners == face):
                raise ValueError(f"Invalid, duplicate or subpixel face {face}")
            lookup[face] = int(material)
    return lookup[owners]


def fill_unassigned(markers):
    _, nearest = ndimage.distance_transform_edt(markers == 0, return_indices=True)
    return markers[tuple(nearest)]


def curve_overlay(source, curves):
    scale = 3
    image = source.resize((source.width * scale, source.height * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    for curve in curves.values():
        points = [tuple(point) for point in (curve + 0.5) * scale]
        draw.line(points, fill="#ff00b1", width=2)
    return image


def compare_sheet(source, curves, markers, candidate, reference, out):
    w, h = source.size
    panel_size = (w * 3, h * 3)
    pending = np.asarray(source).copy()
    assigned = markers > 0
    pending[assigned] = PALETTE[markers[assigned]]
    delta = np.asarray(source).copy()
    changed = candidate != reference
    delta[changed] = (255, 0, 177)
    panels = [
        ("Input crop", source), ("v6 delivered shared curves on input", curve_overlay(source, curves)),
        ("Agent-labeled SVG faces; source shows through unassigned faces", Image.fromarray(pending)),
        ("v6 delivered labels", Image.fromarray(PALETTE[reference])),
        ("SVG-first labels after filling unassigned faces", Image.fromarray(PALETTE[candidate])),
        ("SVG-first vs v6 differences (magenta)", Image.fromarray(delta)),
    ]
    width, height = panel_size
    sheet = Image.new("RGB", (2 * width + 24, 3 * (height + 32) + 42), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (title, image) in enumerate(panels):
        x, y = (index % 2) * (width + 24), (index // 2) * (height + 32)
        sheet.paste(image.resize(panel_size, Image.Resampling.NEAREST), (x, y + 26))
        draw.text((x + 8, y + 4), title, fill="black", font_size=19)
    for label in range(1, len(DENSITY)):
        x, y = 12 + 150 * (label - 1), sheet.height - 29
        draw.rectangle((x, y, x + 18, y + 18), fill=COLORS[label])
        draw.text((x + 24, y), f"{label} / {DENSITY[label]}", fill="black", font_size=18)
    sheet.save(out / "comparison_v6.png")
    overlay(source, boundary_union(candidate)).save(out / "candidate_on_source.png")


def evaluate(candidate, reference):
    result = {}
    for material in range(1, len(DENSITY)):
        actual, expected = candidate == material, reference == material
        result[str(material)] = {
            "iou": round(float((actual & expected).sum() / (actual | expected).sum()), 6),
            "v6_components_px": components(expected),
            "candidate_components_px": components(actual),
        }
    ref_pairs, pairs = adjacencies(reference), adjacencies(candidate)
    return {
        "agreement_with_v6": float(np.mean(candidate == reference)),
        "pixels_different_from_v6": int((candidate != reference).sum()),
        "boundary_distance": boundary_distances(boundary_union(reference), boundary_union(candidate)),
        "missing_adjacencies": sorted(ref_pairs - pairs),
        "extra_adjacencies": sorted(pairs - ref_pairs),
        "per_label": result,
        "lens_x_extent": {
            key: [int(x.min()), int(x.max())]
            for key, mask in (("v6", reference == 8), ("candidate", candidate == 8))
            if len(x := np.where(mask)[1])
        },
    }


def compare_interfaces(candidate, curves, interfaces):
    """Measure v6 curves against candidate pixel edges with the same material pair."""
    report = {}
    for interface in interfaces:
        index = interface["id"]
        if index not in curves:
            continue
        a, b = interface["pair"]
        left, right = candidate[:, :-1], candidate[:, 1:]
        top, bottom = candidate[:-1, :], candidate[1:, :]
        rows_x, cols_x = np.nonzero(((left == a) & (right == b)) | ((left == b) & (right == a)))
        rows_y, cols_y = np.nonzero(((top == a) & (bottom == b)) | ((top == b) & (bottom == a)))
        points = np.column_stack((np.r_[cols_x + 0.5, cols_y], np.r_[rows_x, rows_y + 0.5]))
        curve = curves[index]
        steps = np.r_[0.0, np.linalg.norm(np.diff(curve, axis=0), axis=1)].cumsum()
        sample_at = np.linspace(0, steps[-1], max(2, int(np.ceil(steps[-1] * 4)) + 1))
        uniform = np.column_stack([np.interp(sample_at, steps, d) for d in curve.T])
        distances = cKDTree(points).query(uniform)[0] if len(points) else None
        report[str(index)] = {
            "material_pair": [a, b],
            "candidate_pair_contacts_total": len(points),
            "v6_length_px": round(float(steps[-1]), 3),
            "v6_to_candidate_midpoints_p95_px": (
                round(float(np.percentile(distances, 95)), 3) if distances is not None else None
            ),
            "v6_to_candidate_midpoints_max_px": (
                round(float(distances.max()), 3) if distances is not None else None
            ),
        }
    return report


def segment(out, decisions_path):
    decisions = json.loads(decisions_path.read_text(encoding="utf-8"))
    trace_meta = json.loads((out / "trace.json").read_text(encoding="utf-8"))
    source_path = SOURCES[trace_meta.get("source_variant", "original")]
    svg_path = out / "raw.svg"
    if (fingerprint(svg_path) != decisions["svg_sha256"] or
            fingerprint(svg_path) != trace_meta["svg_sha256"] or
            fingerprint(source_path) != trace_meta["source_sha256"]):
        raise ValueError("Source or SVG changed since the face review")
    owners, _ = face_raster(svg_path.read_text(encoding="utf-8"))
    markers = assign_faces(owners, decisions)
    candidate = fill_unassigned(markers)

    # Read the comparison artifacts only after the candidate is finalized.
    labels_path, curves_path = V6 / "labels.npz", V6 / "curves.npz"
    interfaces_path = V6 / "interface_report.json"
    interfaces = json.loads(interfaces_path.read_text(encoding="utf-8"))
    with np.load(labels_path) as data:
        reference = data["labels"]
    with np.load(curves_path) as data:
        curves = {item["id"]: data[str(item["id"])] for item in interfaces if min(item["pair"]) > 0}
    if candidate.shape != reference.shape:
        raise ValueError("Candidate and v6 reference dimensions disagree")
    source = Image.open(source_path).convert("RGB")
    compare_sheet(source, curves, markers, candidate, reference, out)
    np.savez_compressed(out / "labels.npz", labels=candidate, reviewed_mask=markers > 0)
    write_json(out / "comparison_v6.json", {
        "decision_sha256": fingerprint(decisions_path),
        "reviewed_faces": sum(map(len, decisions["material_faces"].values())),
        "unassigned_face_pixels_filled": int((markers == 0).sum()),
        "reference": {
            "labels_sha256": fingerprint(labels_path), "curves_sha256": fingerprint(curves_path),
            "interface_report_sha256": fingerprint(interfaces_path),
            "internal_curves": len(curves),
        },
        "per_v6_interface": compare_interfaces(candidate, curves, interfaces),
        **evaluate(candidate, reference),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("trace", "segment"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source", choices=SOURCES, help="Input for the trace stage")
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        parser.error("--run-id must contain only letters, digits, underscores or hyphens")
    out = HERE / "runs" / args.run_id
    if args.stage == "trace":
        if out.exists():
            parser.error(f"{out} already exists. Choose a new --run-id.")
        trace(out, args.source or "original")
    elif args.source is not None:
        parser.error("segment uses the source recorded by trace")
    elif args.decisions is None:
        parser.error("segment requires --decisions")
    else:
        segment(out, args.decisions)
    print(out)


if __name__ == "__main__":
    main()
