"""Repeat the reviewed, piecewise corner fits on the archived six-point model."""

import json
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import label as components

from geoseg.modules.curve_editor.crack_boundary import build_crack_boundary_graph
from geoseg.modules.curve_editor.crack_smoothing import (
    SmoothedCrackGraph,
    SmoothedSegment,
    SmoothingConfig,
    _fit,
)
from replay import CASE, HERE, OUT, ROOT, board, digest, distance, read, render
from residual import heat, rasterize, stats

DST = OUT.parent / "ph01_corner_pass_01"


def nearest(p, points):
    return int(np.linalg.norm(points - p, axis=1).argmin())


def constrained_patch(exact, old, anchors, cfg):
    ids = sorted(nearest(p, exact) for p in anchors)
    np.testing.assert_array_equal(sorted(map(tuple, exact[ids])), sorted(map(tuple, anchors)))
    # One and a half knot intervals of the crack chain on either side.
    pad = round(1.5 * cfg.knot_spacing)
    lo, hi = max(0, ids[0] - pad), min(len(exact) - 1, ids[-1] + pad)
    left, right = nearest(exact[lo], old), nearest(exact[hi], old)
    assert left < right and lo < ids[0] <= ids[-1] < hi
    stops = [lo, *ids, hi]
    pieces = []
    for a, b in zip(stops, stops[1:]):
        data = exact[a : b + 1].copy()
        if a == lo:
            data[0] = old[left]
        if b == hi:
            data[-1] = old[right]
        fitted = _fit(data, False, cfg, cfg.smoothing)
        np.testing.assert_array_equal(fitted[[0, -1]], data[[0, -1]])
        pieces.append(fitted[:-1])
    return left, right, np.vstack(pieces)


def sections(path, xy):
    """Nearest x crossing at y+0.5; x may be multivalued across the whole panel."""
    x, y = xy
    a, b = path[:-1], path[1:]
    cut = y + 0.5
    hit = (np.minimum(a[:, 1], b[:, 1]) <= cut) & (cut < np.maximum(a[:, 1], b[:, 1]))
    a, b = a[hit], b[hit]
    xs = a[:, 0] + (cut - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return float(xs[np.abs(xs - x).argmin()])


def scan_atlas(source, rows, before, after, err):
    scan = read(HERE / "corner_residual_scan.json")
    windows = scan["windows"] + scan["controls"]
    cell_w, cell_h = 546, 160
    sheet = Image.new("RGB", (2 * cell_w, math.ceil(len(windows) / 2) * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("msyh.ttc", 15)
    residual = Image.fromarray(heat(err))
    exact = {f"smooth_{r['id']}": before[f"exact_{r['id']}"] for r in rows}
    for i, w in enumerate(windows):
        x, y, r, b = w["bbox"]
        box = (x, y, r + 1, b + 1)
        scale = min(102 / (r + 1 - x), 125 / (b + 1 - y))
        dims = (round((r + 1 - x) * scale), round((b + 1 - y) * scale))
        left, top = (i % 2) * cell_w, (i // 2) * cell_h
        draw.text(
            (left, top),
            w["id"] + "　修前残差 / 底图 / 精确边 / 修前 / 修后",
            font=font,
            fill="#243942",
        )
        tiles = [residual.crop(box), source.crop(box)]
        tiles.extend(render(source, rows, g, box, 4) for g in (exact, before, after))
        for j, im in enumerate(tiles):
            resample = Image.Resampling.LANCZOS if j >= 2 else Image.Resampling.NEAREST
            sheet.paste(im.resize(dims, resample), (left + j * 107, top + 24))
    sheet.save(DST / "scan_windows.png")


def main():
    DST.mkdir(exist_ok=True)
    spec = read(HERE / "corner_locks.json")
    review = read(HERE / "corner_review.json")
    assert review["frozen_scan_sha256"] == digest(HERE / "corner_residual_scan.json")
    assert {
        (p["branch_id"], tuple(a["xy"]))
        for p in review["new_shape_constraints"]
        for a in p["anchors"]
    } == {(p["segment"], tuple(a)) for p in spec["patches"] for a in p["anchors"]}
    replay = read(OUT / "metrics.json")
    baseline = OUT / "curves_after.npz"
    assert digest(baseline) == replay["after_sha256"]
    assert digest(baseline) == review["inputs"]["curves_sha256"]
    meta = read((ROOT / replay["curve_source"]).with_name("metrics.json"))
    cfg = SmoothingConfig(**meta["config"])
    for path, expected in meta["inputs"].items():
        assert digest(ROOT / path) == expected
    folder = (ROOT / replay["curve_source"]).parents[1] / "inputs" / CASE
    source = Image.open(folder / "denoised.png").convert("RGB")
    rgb = np.array(source)
    with np.load(folder / "labels.npz") as f:
        base = f["labels"]
    with np.load(baseline) as f:
        before = dict(f)
    after = before.copy()
    checks = []
    planned = {}
    for patch in spec["patches"]:
        sid = patch["segment"]
        exact, old = before[f"exact_{sid}"], before[f"smooth_{sid}"]
        anchors = np.array(patch["anchors"])
        planned.setdefault(sid, []).append(constrained_patch(exact, old, anchors, cfg))
    for sid, patches in planned.items():
        key = f"smooth_{sid}"
        old = before[key]
        pieces, cursor = [], 0
        for left, right, part in sorted(patches, key=lambda p: p[0]):
            assert cursor <= left
            pieces.extend([old[cursor:left], part])
            cursor = right
        after[key] = np.vstack([*pieces, old[cursor:]])
    for p in spec["patches"]:
        key = f"smooth_{p['segment']}"
        pins = np.array(p["anchors"])
        checks.append(
            {
                "id": p["id"],
                "before_px": [distance(v, before[key]) for v in pins],
                "after_px": [distance(v, after[key]) for v in pins],
            }
        )
        assert max(checks[-1]["after_px"]) < 1e-9
    for p in read(HERE / "edits.json")["patches"]:
        assert all(
            distance(np.array(v), after[f"smooth_{p['interface']}"]) < 1e-9 for v in p["anchors"]
        )

    graph = build_crack_boundary_graph(base)
    items = []
    for seg in graph.segments:
        np.testing.assert_array_equal(seg.vertices, before[f"exact_{seg.id}"])
        items.append(SmoothedSegment(seg, after[f"smooth_{seg.id}"], "ok", None, 0))
    issues = SmoothedCrackGraph(graph, items).validate()
    assert not issues, issues
    rows = meta["segments"]
    pre, post = [rasterize(rows, g, "smooth", base) for g in (before, after)]
    with np.load(OUT / "residual/pixels.npz") as data:
        np.testing.assert_array_equal(pre, data["labels"])
        repair = data["repair_mask"]
        old_error = data["residual_rgb_l2"]
    palette = np.array([[0, 0, 0], *read(OUT / "residual/metrics.json")["palette_rgb"]])
    errs = [np.linalg.norm(rgb.astype(float) - palette[grid], axis=2) for grid in (pre, post)]
    np.testing.assert_allclose(errs[0], old_error, rtol=1e-6)
    assert np.array_equal(pre[repair], post[repair])
    for mat in np.unique(base):
        assert components(pre == mat)[1] == components(post == mat)[1]

    def adjacent(grid):
        edges = set()
        for a, b in ((grid[:-1], grid[1:]), (grid[:, :-1], grid[:, 1:])):
            mask = a != b
            edges.update(
                map(tuple, np.unique(np.sort(np.stack([a[mask], b[mask]], axis=1), axis=1), axis=0))
            )
        return edges

    assert adjacent(pre) == adjacent(post)
    np.savez_compressed(DST / "curves.npz", **after)
    np.savez_compressed(DST / "pixels.npz", labels=post, residual_rgb_l2=errs[1].astype("float32"))
    full = (0, 0, *source.size)
    size = (source.width * 2, source.height * 2)
    clean = source.resize(size, Image.Resampling.NEAREST)
    board(
        [clean, *[render(source, rows, g, full, 2) for g in (before, after)]],
        ("降噪底图", "修前（已补六点）", "修后（锁角分段平滑）"),
    ).save(DST / "whole.png")
    heats = [Image.fromarray(heat(e)).resize(size, Image.Resampling.NEAREST) for e in errs]
    panel = board(
        [heats[0], heats[1], render(Image.fromarray(heat(errs[1])), rows, after, full, 2)],
        ("修前残差", "修后残差", "修后残差与界面"),
    )
    chart = Image.new("RGB", (panel.width, panel.height + 50), "white")
    chart.paste(panel)
    bar = heat(np.tile(np.linspace(0, 60, 480), (12, 1)))
    chart.paste(Image.fromarray(bar), (120, panel.height + 2))
    draw = ImageDraw.Draw(chart)
    font = ImageFont.truetype("msyh.ttc", 16)
    draw.text((8, panel.height), "RGB 色差", font=font, fill="#223540")
    for v in (0, 5, 10, 20, 40, 60):
        draw.text(
            (120 + v * 479 / 60, panel.height + 16),
            str(v) if v < 60 else "60+",
            anchor="mt",
            font=font,
            fill="#223540",
        )
    chart.save(DST / "residual.png")

    details = []
    for p, c in zip(spec["patches"], checks, strict=True):
        box = p["box"]
        x, y, r, b = box
        zoom = 8
        views = [
            source.crop(box).resize(((r - x) * zoom, (b - y) * zoom), Image.Resampling.NEAREST)
        ]
        views.extend(render(source, rows, g, box, zoom) for g in (before, after))
        details.append(board(views, (p["id"] + " 降噪底图", "修前", "修后")))
        roi = np.s_[y:b, x:r]
        c["residual_mean"] = [float(e[roi].mean()) for e in errs]
        c["residual_p95"] = [float(np.percentile(e[roi], 95)) for e in errs]
        c["changed_pixels"] = int((pre[roi] != post[roi]).sum())
    detail = Image.new(
        "RGB", (max(s.width for s in details), sum(s.height for s in details)), "white"
    )
    y = 0
    for s in details:
        detail.paste(s, (0, y))
        y += s.height
    detail.save(DST / "corners.png")
    profile = {}
    for name, g, prefix in (
        ("exact", before, "exact"),
        ("before", before, "smooth"),
        ("after", after, "smooth"),
    ):
        xs = [sections(g[f"{prefix}_116"], v) for v in spec["w4_cuts"]]
        profile[name] = {"x": xs, "horizontal_return_px": xs[1] - xs[0]}
    scan_atlas(source, rows, before, after, errs[0])
    controls = {}
    for w in read(HERE / "corner_residual_scan.json")["controls"]:
        x, y, r, b = w["bbox"]
        controls[w["id"]] = int(
            np.count_nonzero(pre[y : b + 1, x : r + 1] != post[y : b + 1, x : r + 1])
        )
    metrics = {
        "input_sha256": digest(baseline),
        "output_sha256": digest(DST / "curves.npz"),
        "review_scan_sha256": digest(HERE / "corner_residual_scan.json"),
        "changes": [k for k in before if not np.array_equal(before[k], after[k])],
        "unchanged_six_anchors": True,
        "geometric_validation": issues,
        "component_counts_preserved": True,
        "adjacent_material_pairs_preserved": True,
        "repair_pixels_changed": 0,
        "changed_labels": int((pre != post).sum()),
        "before": stats(errs[0]),
        "after": stats(errs[1]),
        "patches": checks,
        "w4_profile": profile,
        "control_pixels_changed": controls,
    }
    (DST / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
