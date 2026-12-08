"""Run the two-panel SVG comparison described in this directory's README."""

import argparse
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
import resvg_py
from scipy import ndimage
import vtracer

from geoseg.api import boundary_union, curve_model_from_labels

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parents[1] / "validation" / "curated"
COLORS = ["#eeeeee", "#332288", "#44aa99", "#117733", "#88ccee",
          "#ddcc77", "#cc6677", "#882255", "#aa4499"]
PALETTE = np.array([tuple(bytes.fromhex(color[1:])) for color in COLORS], dtype=np.uint8)
CASES = {
    "raw_spline": {"mode": "spline", "simplify": 1.0, "filter_speckle": 4},
    "labels_pixel": {"mode": "pixel", "filter_speckle": 0},
    "labels_spline": {"mode": "spline", "simplify": 1.0, "filter_speckle": 0},
}
COMMON = {"hierarchical": "cutout", "optimize": 0, "path_precision": 4}
INDEXED = {"color_precision": 8, "layer_difference": 0}


def load_samples():
    y, x = np.indices((180, 480))
    horizon = 63 + 0.08 * x
    labels = np.where(y < horizon, 1, 2).astype(np.uint8)
    labels[(y >= horizon) & (x >= 165 + 0.85 * (y - horizon))] = 3
    lens = ((x - 314) / 74) ** 2 + ((y - 124 - 0.03 * (x - 314)) / 2.7) ** 2 <= 1
    labels[lens] = 4
    yield "synthetic_layers", Image.fromarray(PALETTE[labels]), labels, {
        "source": "analytic layers in run_baseline.py",
        "thin_lens_label": 4,
    }

    panel = "paper22_fig5a"
    image_path = CORPUS / "images" / f"{panel}.jpg"
    labels_path = CORPUS / "labels" / f"{panel}.npz"
    with np.load(labels_path) as artifact:
        labels = artifact["labels"]
    provenance = {
        path.relative_to(HERE.parents[1]).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in (image_path, labels_path)
    }
    yield panel, Image.open(image_path).convert("RGB"), labels, provenance


def render(svg, *, crisp=False):
    mode = "crisp_edges" if crisp else "geometric_precision"
    png = resvg_py.svg_to_bytes(svg_string=svg, shape_rendering=mode)
    return Image.open(BytesIO(png)).convert("RGBA")


def svg_stats(svg):
    elements = list(ET.fromstring(svg).iter())
    paths = [node for node in elements if node.tag.endswith("}path")]
    commands = [c for path in paths for c in re.findall(r"[A-DF-Za-df-z]", path.get("d", ""))]
    return {
        "paths": len(paths),
        "path_commands_excluding_close": sum(c.upper() != "Z" for c in commands),
        "cubic_commands": sum(c.upper() == "C" for c in commands),
        "fills": len({node.get("fill") for node in paths}),
        "use_elements": sum(node.tag.endswith("}use") for node in elements),
        "bytes": len(svg.encode("utf-8")),
    }


def adjacencies(labels):
    pairs = set()
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1], labels[1:])):
        valid = (a != b) & (a > 0) & (b > 0)
        pairs.update(map(tuple, np.unique(np.sort(np.stack((a[valid], b[valid]), axis=1)),
                                         axis=0).tolist()))
    return pairs


def boundary_distances(reference, candidate):
    if not reference.any() or not candidate.any():
        return None
    to_ref = ndimage.distance_transform_edt(~reference)[candidate]
    to_candidate = ndimage.distance_transform_edt(~candidate)[reference]
    return {
        "candidate_to_reference_p95_px": round(float(np.percentile(to_ref, 95)), 3),
        "reference_to_candidate_p95_px": round(float(np.percentile(to_candidate, 95)), 3),
    }


def components(mask):
    ids, _ = ndimage.label(mask)
    return sorted(np.bincount(ids.ravel())[1:].tolist(), reverse=True)


def roundtrip(svg, labels, ids):
    rgba = np.asarray(render(svg, crisp=True))
    if rgba.shape[:2] != labels.shape:
        raise ValueError("SVG raster dimensions differ from the input")
    recovered = np.full(labels.shape, -1, dtype=np.int16)
    for material in ids:
        exact = (rgba[:, :, :3] == PALETTE[material]).all(axis=2)
        recovered[exact & (rgba[:, :, 3] == 255)] = material

    per_label = {}
    for material in ids:
        before = labels == material
        after = recovered == material
        per_label[str(material)] = {
            "iou": round(float((before & after).sum() / (before | after).sum()), 5),
            "before_component_areas_px": components(before),
            "after_component_areas_px": components(after),
        }
    before_pairs, after_pairs = adjacencies(labels), adjacencies(recovered)
    valid = recovered >= 0
    changed = labels != recovered
    stats = {
        "pixel_agreement": round(float((~changed).mean()), 6),
        "changed_pixels": int(changed.sum()),
        "invalid_pixels": int((~valid).sum()),
        "missing_adjacencies": sorted(before_pairs - after_pairs),
        "extra_adjacencies": sorted(after_pairs - before_pairs),
        "per_label": per_label,
    }
    return recovered, stats


def draw_existing_curves(labels):
    model = curve_model_from_labels(labels)
    layer = Image.new("1", labels.shape[::-1])
    draw = ImageDraw.Draw(layer)
    for interface in model:
        points = [(round(point.x), round(point.y)) for point in interface.points]
        if interface.closed:
            points.append(points[0])
        draw.line(points, fill=1)
    return np.asarray(layer), len(model), sum(len(curve.points) for curve in model)


def overlay(source, boundary):
    rgb = np.asarray(source).copy()
    rgb[boundary] = (255, 0, 177)
    return Image.fromarray(rgb)


def comparison_sheet(panels, ids):
    panel_width, panel_height = panels[0][1].size
    width = 570
    height = round(panel_height * width / panel_width)
    sheet = Image.new("RGB", (2 * width + 36, 3 * (height + 30) + 48), "#f3f3f3")
    draw = ImageDraw.Draw(sheet)
    for index, (title, panel) in enumerate(panels):
        left = 12 + (index % 2) * (width + 12)
        top = 8 + (index // 2) * (height + 30)
        draw.text((left, top), title, fill="#111111", font_size=15)
        sheet.paste(panel.resize((width, height), Image.Resampling.NEAREST), (left, top + 22))
    top = sheet.height - 24
    for index, material in enumerate(ids):
        left = 12 + index * 91
        draw.rectangle((left, top, left + 14, top + 13), fill=COLORS[material], outline="#111111")
        draw.text((left + 19, top - 1), f"label {material}", fill="#111111", font_size=14)
    return sheet


def run_sample(out, source, labels, provenance):
    if source.size != labels.shape[::-1]:
        raise ValueError(f"Input dimensions disagree for {out.name}: {source.size}, {labels.shape}")
    ids = [int(i) for i in np.unique(labels)]
    if ids[0] < 0 or ids[-1] >= len(COLORS):
        raise ValueError(f"Unexpected label IDs for {out.name}: {ids}")
    out.mkdir()
    indexed_image = Image.fromarray(PALETTE[labels])
    reference = boundary_union(labels)
    current, curves, points = draw_existing_curves(labels)
    metrics = {
        "input": provenance, "shape": list(labels.shape),
        "reference_adjacencies": sorted(adjacencies(labels)),
        "geoseg": {"interfaces": curves, "control_points": points,
                   "boundary_distance": boundary_distances(reference, current)},
        "vtracer": {},
    }
    panels = [("Original crop", source), ("GeoSeg curves on original", overlay(source, current))]
    paths = {}
    for name, settings in CASES.items():
        is_indexed = name.startswith("labels")
        image = (indexed_image if is_indexed else source).convert("RGBA")
        color_settings = {**INDEXED, "palette": [COLORS[i] for i in ids]} if is_indexed else {}
        config = vtracer.Config(**COMMON, **settings, **color_settings)
        svg = config.convert_pixels(image.tobytes(), *image.size)
        (out / f"{name}.svg").write_text(svg, encoding="utf-8")
        result = svg_stats(svg)
        if is_indexed:
            recovered, diagnostic = roundtrip(svg, labels, ids)
            boundary = boundary_union(recovered)
            result.update(diagnostic, boundary_distance=boundary_distances(reference, boundary))
            paths[name] = overlay(source, boundary)
            np.savez_compressed(out / f"{name}.npz", labels=recovered)
        else:
            paths[name] = render(svg).convert("RGB")
        metrics["vtracer"][name] = result

    panels.extend([
        ("VTracer on original crop", paths["raw_spline"]),
        ("Reference labels (ID colors)", indexed_image),
        ("VTracer labels / pixel: boundaries", paths["labels_pixel"]),
        ("VTracer labels / spline: boundaries", paths["labels_spline"]),
    ])
    comparison_sheet(panels, ids).save(out / "comparison.png")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        parser.error("--run-id must contain only letters, digits, underscores or hyphens")
    out = HERE / "runs" / args.run_id
    if out.exists():
        parser.error(f"{out} already exists. Choose a new --run-id.")
    out.mkdir(parents=True)
    report = {
        "versions": {pkg: version(pkg) for pkg in ("vtracer", "resvg-py", "geoseg")},
        "settings": {"common": COMMON, "indexed": INDEXED, "cases": CASES},
        "samples": {
            name: run_sample(out / name, source, labels, provenance)
            for name, source, labels, provenance in load_samples()
        },
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(out / "metrics.json")


if __name__ == "__main__":
    main()
