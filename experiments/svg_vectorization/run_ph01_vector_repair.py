"""Use labeled VTracer faces to restore missed contacts in ph01 Page 8 Panel 3."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import vtracer

from geoseg.api import boundary_union, build_crack_boundary_graph
from run_baseline import CASES, COMMON, CORPUS, HERE
from run_vector_first import face_raster, write_faces, write_json

PANEL = "ph01_page8_panel3"
CROP = (28, 0, 258, 335)
ROOT = HERE.parents[1]
OUTPUT = HERE.parent / "multiscene_boundary" / "runs"
CONFIGS = {
    "default": {**COMMON, **CASES["raw_spline"]},
    "fine_colors": {**COMMON, **CASES["raw_spline"], "color_precision": 8, "layer_difference": 8},
}
COLORS = np.array([
    (245, 245, 245), (77, 130, 168), (151, 131, 171), (121, 84, 57),
    (162, 114, 86), (111, 128, 86), (192, 102, 69), (205, 199, 247),
], dtype=np.uint8)


def trace(out, config):
    out.mkdir(parents=True)
    source_path = CORPUS / "images" / f"{PANEL}.jpg"
    source = Image.open(source_path).convert("RGB").crop(CROP)
    rgba = source.convert("RGBA")
    svg = vtracer.Config(**config).convert_pixels(rgba.tobytes(), *rgba.size)
    owners, fills = face_raster(svg)
    if owners.shape != (source.height, source.width):
        raise ValueError("Unexpected SVG raster shape")
    (out / "trace.svg").write_text(svg, encoding="utf-8")
    write_faces(out, source, svg, owners, fills)
    np.savez_compressed(out / "faces.npz", owners=owners)
    write_json(out / "input.json", {
        "source": source_path.relative_to(ROOT).as_posix(),
        "source_sha256": sha256(source_path.read_bytes()).hexdigest(),
        "crop_xyxy": CROP, "coordinate_map": "full_panel_xy = svg_xy + (28, 0)",
        "vtracer": version("vtracer"), "resvg": version("resvg-py"), "config": config,
        "svg_sha256": sha256(svg.encode("utf-8")).hexdigest(),
        "total_faces": len(fills), "uncovered_pixels": int((owners == 0).sum()),
    })
    print(out, len(fills), "SVG paths", flush=True)


def select_faces(owners, before, choices):
    x0, y0, x1, y1 = CROP
    old, new = choices["old_label"], choices["new_label"]
    before_crop = before[y0:y1, x0:x1]
    combined = np.zeros_like(owners, dtype=bool)
    records = []
    for spec in choices["regions"]:
        left, top, right, bottom = spec["box_xyxy"]
        seed_x, seed_y = spec["seed_xy"]
        if not (x0 <= left <= seed_x < right <= x1 and y0 <= top <= seed_y < bottom <= y1):
            raise ValueError(f"Review windows must contain their seeds: {spec['name']}")
        box = np.s_[top-y0:bottom-y0, left-x0:right-x0]
        eligible = np.isin(owners[box], spec["path_ids"]) & (before_crop[box] == old)
        regions, _ = ndimage.label(eligible)
        selected = regions[seed_y-top, seed_x-left]
        if selected == 0:
            raise ValueError(f"Seed is outside the requested face: {spec['name']}")
        mask = regions == selected
        if np.any(combined[box] & mask):
            raise ValueError("Two reviews selected the same SVG face pixels")
        combined[box] |= mask
        records.append({**spec, "pixels": int(mask.sum()),
                        "discarded_disconnected_pixels": int((eligible & ~mask).sum())})
    candidate = before.copy()
    candidate[y0:y1, x0:x1][combined] = new
    return candidate, records


def close_reviewed_slivers(before, candidate, decisions):
    """Join short runs to the retained outer edges only in visually reviewed strips."""
    old, new = decisions["old_label"], decisions["new_label"]
    face_only = candidate.copy()
    counts = []
    for spec in decisions.get("edge_slivers", []):
        x0, y0, x1, y1 = spec["box_xyxy"]
        old_view = before[y0:y1, x0:x1]
        new_view = candidate[y0:y1, x0:x1]
        check_view = face_only[y0:y1, x0:x1]
        if spec["scan"] == "top":
            old_view, new_view, check_view = old_view.T, new_view.T, check_view.T
        count = 0
        for old_line, result_line, face_line in zip(old_view, new_view, check_view):
            first_old = np.flatnonzero(old_line == old)
            first_face = np.flatnonzero(face_line == new)
            if not len(first_old) or not len(first_face):
                continue
            start, stop = int(first_old[0]), int(first_face[0])
            if 0 < stop - start <= spec["max_gap_px"] and np.all(old_line[start:stop] == old):
                fill = result_line[start:stop] == old
                count += int(fill.sum())
                result_line[start:stop][fill] = new
        counts.append({**spec, "pixels": count})
    return counts


def contact_mask(labels, a, b):
    # Mark one side, to display the restored interface without obscuring the fill change.
    mask = np.zeros_like(labels, dtype=bool)
    mask[:, 1:] |= (labels[:, 1:] == a) & (labels[:, :-1] == b)
    mask[:, :-1] |= (labels[:, :-1] == a) & (labels[:, 1:] == b)
    mask[1:, :] |= (labels[1:, :] == a) & (labels[:-1, :] == b)
    mask[:-1, :] |= (labels[:-1, :] == a) & (labels[1:, :] == b)
    return mask


def add_lines(source, old_boundary, recovered):
    rgb = np.asarray(source).copy()
    rgb[old_boundary] = (44, 225, 240)
    rgb[recovered] = (255, 55, 186)
    return Image.fromarray(rgb)


def render_review(out, image, before, after, interfaces):
    x0, y0, x1, y1 = CROP
    source = image.crop(CROP)
    old_boundary = boundary_union(before[y0:y1, x0:x1])
    recovered = interfaces[y0:y1, x0:x1]
    empty = np.zeros_like(recovered)
    panels = [
        ("Source", source),
        ("Before | existing edges", add_lines(source, old_boundary, empty)),
        ("After | restored edges in magenta", add_lines(source, old_boundary, recovered)),
        ("Repaired labels | light purple = 7", Image.fromarray(COLORS[after[y0:y1, x0:x1]])),
    ]
    w, h = source.width * 2, source.height * 2
    sheet = Image.new("RGB", (len(panels) * (w + 11) + 5, h + 68), "#15181c")
    draw = ImageDraw.Draw(sheet)
    for i, (title, content) in enumerate(panels):
        x = i * (w + 11) + 6
        draw.text((x, 8), title, fill="white", font_size=18)
        sheet.paste(content.resize((w, h), Image.Resampling.NEAREST), (x, 32))
    for label, color in enumerate(COLORS):
        x = 14 + label * 103
        draw.rectangle((x, h + 44, x + 20, h + 60), fill=tuple(color.tolist()))
        draw.text((x + 26, h + 43), str(label), fill="white", font_size=16)
    sheet.save(out / "comparison.png")
    for name, box in {"left_contact": (28, 12, 177, 184), "right_contact": (166, 71, 258, 179)}.items():
        panels = [image.crop(box), add_lines(image, boundary_union(before), interfaces).crop(box)]
        w = (box[2] - box[0]) * 3
        h = (box[3] - box[1]) * 3
        detail = Image.new("RGB", (2 * w + 12, h + 31), "#15181c")
        pen = ImageDraw.Draw(detail)
        for idx, name_panel in enumerate(("Source", "Restored contact (magenta)")):
            left = idx * (w + 12)
            pen.text((left + 5, 5), name_panel, fill="white", font_size=17)
            detail.paste(panels[idx].resize((w,h), Image.Resampling.NEAREST), (left, 29))
        detail.save(out / f"{name}.png")


def repair(root, review_path):
    decisions = json.loads(review_path.read_text(encoding="utf-8"))
    traced = root / decisions["trace"]
    svg = (traced / "trace.svg").read_text(encoding="utf-8")
    if sha256(svg.encode("utf-8")).hexdigest() != decisions["svg_sha256"]:
        raise ValueError("SVG path IDs changed since review")
    source_path = CORPUS / "images" / f"{PANEL}.jpg"
    label_path = CORPUS / "labels" / f"{PANEL}.npz"
    source_hash = sha256(source_path.read_bytes()).hexdigest()
    trace_config = json.loads((traced / "input.json").read_text(encoding="utf-8"))
    if source_hash != trace_config["source_sha256"] or tuple(trace_config["crop_xyxy"]) != CROP:
        raise ValueError("Source crop changed since SVG tracing")
    image = Image.open(source_path).convert("RGB")
    with np.load(label_path) as base:
        before = base["labels"]
    if before.shape != image.size[::-1]:
        raise ValueError("Original labels do not align with the source")
    owners, _ = face_raster(svg)
    after, records = select_faces(owners, before, decisions)
    adjustments = close_reviewed_slivers(before, after, decisions)
    a, b = decisions["old_label"], decisions["new_label"]
    if np.any(before == b) or not np.array_equal(np.where(after == b, a, after), before):
        raise ValueError("Repair modified pixels outside the old material or reused an existing ID")
    graph = build_crack_boundary_graph(after)
    errors = graph.validate()
    if errors:
        raise ValueError(errors)
    interface = contact_mask(after, b, a)
    out = root / ("repair_aligned" if adjustments else "repair")
    out.mkdir()
    np.savez_compressed(out / "labels.npz", labels=after)
    np.savez_compressed(out / "restored_contacts.npz", changed=after != before, contact=interface)
    render_review(out, image, before, after, interface)
    segments = graph.segments_for_pair(a, b)
    _, n = ndimage.label(after == b)
    write_json(out / "metrics.json", {
        "source_sha256": source_hash,
        "original_labels_sha256": sha256(label_path.read_bytes()).hexdigest(),
        "review_sha256": sha256(review_path.read_bytes()).hexdigest(),
        "svg_sha256": decisions["svg_sha256"],
        "retagged_pixels": int((before != after).sum()),
        "new_label_components_4": int(n),
        "contact_segments": [{"id": s.id, "length_grid_px": s.length,
                              "start_xy": s.vertices[0].tolist(), "end_xy": s.vertices[-1].tolist()}
                             for s in segments],
        "regions": records,
        "reviewed_sliver_adjustments": adjustments,
    })
    print(out, [record["pixels"] for record in records], "split pixels", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="ph01_repair_01")
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        parser.error("invalid run ID")
    if args.review:
        repair(OUTPUT / args.run_id, args.review)
    else:
        for tag, config in CONFIGS.items():
            trace(OUTPUT / args.run_id / tag, config)


if __name__ == "__main__":
    main()
