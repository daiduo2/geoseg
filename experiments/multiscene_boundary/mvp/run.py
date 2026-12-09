"""Build the offline boundary MVP from the eight reviewed, denoised partitions."""

import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from geoseg.api import SmoothingConfig, build_crack_boundary_graph, smooth_crack_boundary_graph
from geoseg.modules.curve_editor.crack_smoothing import SmoothedCrackGraph, SmoothedSegment

HERE = Path(__file__).resolve().parent
SUITE = HERE.parent
ROOT = SUITE.parents[1]
for sub in (SUITE, SUITE / "ph01_replay", SUITE / "ph01_faces"):
    sys.path.insert(0, str(sub))
from corner_pass import constrained_patch  # noqa: E402
from deliver import export_faces  # noqa: E402
from replay import read, digest  # noqa: E402
from residual import heat, rasterize  # noqa: E402
from run_comparison import measure_junctions  # noqa: E402

CASES = read(SUITE / "current_cases.json")["cases"]
PH = "ph01_page8_panel3"
RESULT = ROOT / "deliverables/geoseg_mvp_20261209"


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def apply_points(row, points, exact, original, cfg):
    if row["closed"] or row["kind"] != "interface":
        raise ValueError("Only open internal interfaces support manual pins in this MVP")
    idx = sorted(set(tuple(p) for p in points))
    if not idx:
        raise ValueError("Missing pins")
    # Fit just the neighborhoods of the clicked turns. Keep independent
    # shoulders when consecutive pins are more than two local pads apart.
    indices = []
    for p in idx:
        hit = np.flatnonzero((exact == p).all(axis=1))
        if len(hit) != 1 or hit[0] in (0, len(exact) - 1):
            raise ValueError(f"Choose a unique interior vertex, got {p}")
        indices.append(int(hit[0]))
    ids = np.sort(indices)
    groups = np.split(ids, np.where(np.diff(ids) > 3 * cfg.knot_spacing)[0] + 1)
    pieces = []
    cursor = 0
    for group in groups:
        left, right, part = constrained_patch(exact, original, exact[group], cfg)
        if left < cursor:
            raise ValueError("Control neighborhoods overlap after projection")
        pieces.extend([original[cursor:left], part])
        cursor = right
    return np.vstack([*pieces, original[cursor:]])


def display_overlay(panel, rows, curves):
    """Render the fitted centreline with a dark casing at the viewer's display scale."""
    zoom = min(1090 / panel.width, 580 / panel.height)
    scale = zoom * 3
    size = tuple(round(v * scale) for v in panel.size)
    image = panel.resize(size, Image.Resampling.NEAREST)
    pen = ImageDraw.Draw(image)
    paths = []
    for row in rows:
        if row["kind"] == "interface":
            points = curves[f"smooth_{row['id']}"]
            if row["closed"]:
                points = np.vstack([points, points[0]])
            paths.append(list(map(tuple, points * scale)))
    for color, width in [("#15334a", 12), ("#41ffed", 7)]:
        for path in paths:
            pen.line(path, fill=color, width=width, joint="curve")
    return image.resize(tuple(round(v * zoom * 2) for v in panel.size), Image.Resampling.LANCZOS)


def run_case(case, dest, edits=None):
    parent = SUITE / "runs" / CASES[case]
    lineage = read(parent / "inputs" / case / "lineage.json")
    archived = read(parent / case / "metrics.json")
    for name, sha in archived["inputs"].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Input changed: {name}")
    with np.load(ROOT / lineage["labels"]) as f:
        labels = f["labels"]
    input_hash = digest(ROOT / lineage["labels"])
    panel = Image.open(ROOT / lineage["denoised"]).convert("RGB")
    rgb = np.array(panel)
    assert panel.size == labels.shape[::-1]
    cfg = SmoothingConfig(**archived["config"])
    graph = build_crack_boundary_graph(labels)
    assert not graph.validate()
    fitted = smooth_crack_boundary_graph(graph, cfg)
    rows = []
    curves = {}
    patches = {}
    if edits:
        if (edits["case"], edits["labels_sha256"]) != (case, input_hash):
            raise ValueError("Control points refer to a different input")
        for patch in edits["patches"]:
            patches.setdefault(int(patch["segment"]), []).extend(patch["anchors"])
    segments = []
    paths = []
    for model in fitted.segments:
        s = model.segment
        row = dict(id=s.id, pair=s.labels_pair, closed=s.closed, kind=s.kind)
        rows.append(row)
        line = model.points
        if s.id in patches:
            line = apply_points(row, patches.pop(s.id), s.vertices, line, cfg)
        curves[f"exact_{s.id}"] = s.vertices
        curves[f"smooth_{s.id}"] = line
        segments.append(SmoothedSegment(s, line, model.status, None, model.max_displacement))
        if s.kind == "interface" and not s.closed:
            paths.append([s.id, s.vertices.astype(int).tolist()])
    if patches:
        raise ValueError("Unknown interface")
    model = SmoothedCrackGraph(graph, segments)
    assert not model.validate()
    np.testing.assert_array_equal(rasterize(rows, curves, "exact", labels), labels)
    result = rasterize(rows, curves, "smooth", labels)
    pal = np.zeros((int(labels.max()) + 1, 3), int)
    for k in np.unique(labels):
        pal[k] = np.median(rgb[labels == k], axis=0).astype(int)
    err = np.linalg.norm(rgb.astype(float) - pal[result], axis=2)
    junctions = measure_junctions(graph, model, labels)
    marks = read(SUITE / "denoised_review_points.json")["panels"][case]
    stats = Counter(m.status for m in segments if m.segment.kind == "interface")
    record = dict(
        case=case,
        labels_sha256=input_hash,
        denoised_sha256=digest(ROOT / lineage["denoised"]),
        shape=list(panel.size),
        interfaces=sum(stats.values()),
        fit=dict(stats),
        marks=marks,
        junctions=len(junctions),
        max_junction_drift=max((j["max_departure_px"] for j in junctions), default=0),
        source=lineage["method"],
        config=archived["config"],
        manual=edits,
    )
    if edits is None:
        with np.load(parent / case / "curves.npz") as old:
            for key, v in curves.items():
                np.testing.assert_allclose(v, old[key], atol=1e-8, rtol=0)
    dest.mkdir(parents=True, exist_ok=True)
    panel.save(dest / "panel.png")
    Image.fromarray(heat(err)).save(dest / "residual.png")
    display_overlay(panel, rows, curves).save(dest / "overlay.png")
    np.savez_compressed(dest / "labels.npz", labels=result, palette_rgb=pal)
    export_faces(rows, curves, result, pal, dest / "materials.svg")
    write(dest / "record.json", record)
    return record, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--edits", type=Path)
    parser.add_argument("--out", type=Path, default=RESULT)
    args = parser.parse_args()
    if args.edits and (not args.case or args.out.resolve() == RESULT.resolve()):
        parser.error("To replay edits use --case and a separate --out directory")
    if args.case and args.out.resolve() == RESULT.resolve():
        parser.error("Use a separate --out for a single case")
    ids = [args.case] if args.case else list(CASES)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Select a new or empty output directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        active = Path(tmp) / "site"
        active.mkdir()
        data = {}
        for case in ids:
            record, paths = run_case(case, active / case, read(args.edits) if args.edits else None)
            data[case] = dict(record=record, paths=paths)
            print(case, record["interfaces"], record["max_junction_drift"], flush=True)
        if PH in ids:
            folder = active / PH
            accept = SUITE / "runs/ph01_acceptance_01"
            for name in ("merge_candidate.svg", "merge_candidate.npz", "windows.png", "whole.png"):
                shutil.copy2(accept / name, folder / name)
            shutil.copy2(SUITE / "runs/ph01_corner_pass_01/corners.png", folder / "corners.png")
        for case in ids:
            if not case.startswith("newimage_"):
                continue
            folder = SUITE / "runs/granularity_lab/v1" / case
            data[case]["bins"] = {}
            for k in (4, 8, 16, 32):
                src = folder / f"U{k:02}"
                shutil.copy2(src / "overlay.png", active / case / f"bins{k}.png")
                data[case]["bins"][k] = read(src / "metrics.json")["components"]
        (active / "cases.js").write_text(
            "const cases=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";",
            encoding="utf8",
        )
        page = (HERE / "index.html").read_text(encoding="utf8")
        review = SUITE / "runs/granularity_lab/continuous_review/review.html"
        if review.is_file() and any(case.startswith("newimage_") for case in ids):
            shutil.copy2(review, active / "continuous.html")
        else:
            page = page.replace('data-reviewed="yes"', 'data-reviewed="no"')
        console = SUITE / "runs/granularity_lab/rounds_transfer_01/index.html"
        independent = SUITE / "runs/granularity_lab/independent_01/index.html"
        if any(case.startswith("newimage_") for case in ids) and independent.is_file():
            console = independent
            page = page.replace('id="independent" hidden', 'id="independent"')
        legacy = SUITE / "runs/granularity_lab/p1_rounds_01/index.html"
        review_sessions = [
            SUITE / "runs/granularity_lab/p1_rounds_01/session2.json",
            SUITE / "runs/granularity_lab/rounds_transfer_01/p0/session2.json",
            SUITE / "runs/granularity_lab/rounds_transfer_01/p2/session2.json",
            SUITE / "granularity/uge6b_merge/session2.json",
        ]
        if any(case.startswith("newimage_") for case in ids) and all(path.is_file() for path in review_sessions):
            subprocess.run(
                [sys.executable, str(SUITE / "granularity/build_rounds.py"), "--out", str(active / "p1_rounds.html"),
                 *[arg for path in review_sessions for arg in ("--session", str(path))]], check=True
            )
            page = page.replace('id="independent" hidden', 'id="independent"')
        elif any(case.startswith("newimage_") for case in ids) and console.is_file():
            shutil.copy2(console, active / "p1_rounds.html")
        elif "newimage_p1" in ids and legacy.is_file():
            shutil.copy2(legacy, active / "p1_rounds.html")
            page = page.replace('data-available="suite"', 'data-available="p1"')
        else:
            page = page.replace('data-available="suite"', 'data-available="no"')
        (active / "index.html").write_text(page, encoding="utf8")
        if args.out.exists():
            args.out.rmdir()  # Verified empty above; rmdir also refuses concurrent contents.
        active.rename(args.out)


if __name__ == "__main__":
    main()
