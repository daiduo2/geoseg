"""Replay explicit control-point edits on the archived full-panel geometry."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SUITE = HERE.parent
ROOT = SUITE.parents[1]
CASE = "ph01_page8_panel3"
OUT = SUITE / "runs/ph01_full_replay_01"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(source, rows, grids, box, scale):
    x, y, r, b = box
    tile = source.crop(box).resize(((r-x)*scale, (b-y)*scale), Image.Resampling.NEAREST)
    pen = ImageDraw.Draw(tile)
    for row in rows:
        if row["kind"] != "interface":
            continue
        points = grids[f"smooth_{row['id']}"]
        if row["closed"]:
            points = np.vstack([points, points[0]])
        screen = (points - [x, y]) * scale - 0.5
        pen.line(list(map(tuple, screen)), fill="#33d9ff", width=max(1, round(scale/3)))
    return tile


def board(tiles, titles):
    w, h = tiles[0].size
    canvas = Image.new("RGB", (len(tiles)*(w+12)+4, h+45), "white")
    pen = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("msyh.ttc", 19)
    except OSError:
        font = ImageFont.load_default(size=19)
        titles = ("Denoised", "Before", "After")
    for i, (tile, title) in enumerate(zip(tiles, titles, strict=True)):
        x = 8+i*(w+12)
        canvas.paste(tile, (x, 36))
        pen.text((x, 4), title, fill="#233a40", font=font)
    return canvas


def distance(xy, path):
    starts, steps = path[:-1], np.diff(path, axis=0)
    denom = (steps*steps).sum(axis=1)
    weight = np.divide(((xy-starts)*steps).sum(axis=1), denom,
                       out=np.zeros_like(denom), where=denom>0).clip(0, 1)
    return float(np.linalg.norm(starts+weight[:, None]*steps-xy, axis=1).min())


def main():
    baseline = SUITE / "runs" / read(SUITE/"current_cases.json")["cases"][CASE]
    history = baseline/CASE
    lineage = read(baseline/"inputs"/CASE/"lineage.json")
    metrics = read(history/"metrics.json")
    for path, sha in (lineage["hashes"] | metrics["inputs"]).items():
        assert digest(ROOT/path) == sha
    source = Image.open(ROOT/lineage["denoised"]).convert("RGB")
    (OUT/"blind").mkdir(parents=True, exist_ok=True)
    for dest, original in (("source.png", ROOT/lineage["denoised"]), ("full.png", history/"comparison.png")):
        if not (OUT/"blind"/dest).exists():
            shutil.copyfile(original, OUT/"blind"/dest)
    assert digest(OUT/"blind/source.png") == digest(ROOT/lineage["denoised"])
    assert digest(OUT/"blind/full.png") == digest(history/"comparison.png")
    actions = read(HERE/"edits.json")
    curves = history/"curves.npz"
    assert digest(curves) == actions["before_sha256"]
    with np.load(curves) as f:
        before = dict(f)
    after = before.copy()
    checks = []
    for patch in actions["patches"]:
        key = "smooth_" + str(patch["interface"])
        old = before[key]
        l, r = patch["shoulder_indices"]
        assert 0 <= l < r < len(old) and key not in [c["key"] for c in checks]
        anchors = np.asarray(patch["anchors"], dtype=float)
        new = np.vstack([old[:l+1], anchors, old[r:]])
        after[key] = new
        assert np.array_equal(old[:l+1], new[:l+1]) and np.array_equal(old[r:], new[-len(old[r:]):])
        changed_span = np.vstack([old[l:r+1], anchors])
        low, high = changed_span.min(axis=0), changed_span.max(axis=0)
        neighbors = []
        for row in metrics["segments"]:
            k = f"smooth_{row['id']}"
            if k == key:
                continue
            other = before[k]
            if row["closed"]:
                other = np.vstack([other, other[:1]])
            a, b = other[:-1], other[1:]
            if (((np.maximum(a,b)>=low) & (np.minimum(a,b)<=high)).all(axis=1)).any():
                neighbors.append(row["id"])
        assert not neighbors, f"Check neighboring segments in edited span: {neighbors}"
        exact = before[f"exact_{patch['interface']}"]
        inside = ((exact >= np.floor(low)) & (exact <= np.ceil(high))).all(axis=1)
        residuals = {}
        for name, path in (("before", old), ("after", new)):
            deviations = [distance(p, path) for p in exact[inside]]
            residuals[name] = {"mean_px": float(np.mean(deviations)), "max_px": max(deviations)}
        checks.append({"key": key, "shoulders_xy": old[[l, r]].tolist(),
                       "other_segments_overlapping_edit_bbox": neighbors,
                       "exact_vertices_in_rounded_bbox": int(inside.sum()),
                       "exact_vertex_to_curve": residuals,
                       "before_px": [distance(p, old) for p in anchors],
                       "after_px": [distance(p, new) for p in anchors]})
    out_curves = OUT/"curves_after.npz"
    np.savez_compressed(out_curves, **after)
    with np.load(out_curves) as saved:
        assert set(saved.files) == set(before)
        for key in saved.files:
            np.testing.assert_array_equal(saved[key], after[key])
    full = (0, 0, *source.size)
    details = []
    views = [("whole", full, 2)] + [(str(p["interface"]),tuple(p["zoom_xyxy"]),7)
                                    for p in actions["patches"]]
    for name, box, scale in views:
        tiles = [source.crop(box).resize(((box[2]-box[0])*scale,(box[3]-box[1])*scale),
                                        Image.Resampling.NEAREST)]
        tiles += [render(source, metrics["segments"], state, box, scale) for state in (before, after)]
        sheet = board(tiles, ("降噪底图", "补点前", "补点后"))
        if name == "whole":
            sheet.save(OUT/"whole.png")
            diff_box = ImageChops.difference(tiles[1], tiles[2]).getbbox()
            changed_box = [v/scale for v in diff_box]
        else:
            details.append(sheet)
    contact = Image.new("RGB", (max(t.width for t in details), sum(t.height for t in details)), "white")
    top = 0
    for sheet in details:
        contact.paste(sheet, (0, top))
        top += sheet.height
    contact.save(OUT/"detail.png")
    report = {"curve_source": curves.relative_to(ROOT).as_posix(), "input_hashes": metrics["inputs"],
              "before_sha256": digest(curves), "after_sha256": digest(out_curves),
              "changed_keys": [k for k in before if not np.array_equal(before[k], after[k])],
              "interfaces_total": sum(r["kind"]=="interface" for r in metrics["segments"]),
              "changed_render_bbox_panel_xyxy": changed_box, "checks": checks}
    (OUT/"metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
