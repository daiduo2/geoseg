"""Rebuild changed material interfaces, carry forward locked geometry, and audit the delivery."""

import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import label as label_components
from skimage.measure import approximate_polygon

from geoseg.modules.curve_editor.crack_boundary import build_crack_boundary_graph
from geoseg.modules.curve_editor.crack_smoothing import SmoothedCrackGraph, SmoothedSegment
from history import ROOF

HERE = Path(__file__).resolve().parent
SUITE = HERE.parent
sys.path.insert(0, str(SUITE / "ph01_replay"))
from replay import CASE, ROOT, digest, distance, read, render  # noqa: E402
from residual import heat, rasterize, stats  # noqa: E402

RUNS = SUITE / "runs"
PRIOR = RUNS / "ph01_corner_pass_01"
OUT = RUNS / "ph01_face_repair_01"
HISTORY = RUNS / "denoised_03" / CASE
INPUT = HISTORY.parent / "inputs" / CASE


def simple_path(points, closed):
    if closed:
        line = approximate_polygon(np.vstack([points, points[:1]]), tolerance=0.45)
        return line[:-1] if len(line) > 3 else points
    return approximate_polygon(points, tolerance=0.45)


def rebuild(graph, old, old_rows, pins):
    by_pair = {}
    for row in old_rows:
        by_pair.setdefault(tuple(row["pair"]), []).append(row)
    curves, rows, preserved = {}, [], {}
    for segment in graph.segments:
        exact = segment.vertices
        sid = segment.id
        pair = segment.labels_pair
        key = f"smooth_{sid}"
        curves[f"exact_{sid}"] = exact
        prior_id = None
        for row in by_pair.get(pair, []):
            raw = old[f"exact_{row['id']}"]
            if np.array_equal(exact, raw) or np.array_equal(exact, raw[::-1]):
                prior_id = row["id"]
                path = old[f"smooth_{prior_id}"]
                curves[key] = path if np.array_equal(exact, raw) else path[::-1]
                preserved[prior_id] = sid
                break
        if prior_id is None:
            curves[key] = (
                exact if segment.kind == "domain_edge" else simple_path(exact, segment.closed)
            )
        rows.append(
            {
                "id": sid,
                "pair": pair,
                "closed": segment.closed,
                "kind": segment.kind,
                "complete_prior_branch": prior_id,
            }
        )

    # Face repairs are confined to the other contacts. Require every locked
    # branch to retain its entire archived geometry, even if its ID changes.
    if set(pins).difference(preserved):
        raise ValueError(
            f"Repair changed a locked source branch: {set(pins).difference(preserved)}"
        )
    return curves, rows, preserved


def info(grid, error, box):
    x, y, r, b = box
    g = grid[y:b, x:r]
    return {
        "xyxy": box,
        "residual": stats(error[y:b, x:r]),
        "material_components": {int(k): label_components(g == k)[1] for k in np.unique(g)},
        "internal_edge_length_px": int((g[1:] != g[:-1]).sum() + (g[:, 1:] != g[:, :-1]).sum()),
    }


def trace_checks(grid):
    # Centres and the two cross-band stripes were read off the denoised image.
    seeds = [
        (7, 53),
        (25, 50),
        (65, 29),
        (96, 15),
        (105, 13),
        (118, 10),
        (119, 10),
        (126, 9),
        (138, 9),
        (145, 9),
        (148, 9),
        (149, 9),
        (158, 11),
        (177, 32),
        (220, 50),
    ]
    cc, _ = label_components(grid == 3)
    hits = [int(cc[y, x]) for x, y in seeds]
    columns = np.arange(grid.shape[1])
    sampled_rows = np.rint(np.interp(columns, *np.asarray(ROOF).T)).astype(int)
    complete = grid[sampled_rows, columns] == 3
    sliver = []
    bottom = {}
    for x in range(115):
        col = grid[:, x]
        ys = np.flatnonzero((col == 10) & (np.arange(len(col)) >= 247))
        if not len(ys):
            continue
        stop = int(ys[-1]) + 1
        orange = np.flatnonzero(col[stop:] == 11)
        if not len(orange):
            continue
        if int(orange[0]) > 0:
            sliver.append(x)
        if x in (15, 16, 17, 18, 19, 20, 21):
            bottom[x] = stop
    return {
        "brown_xy": seeds,
        "brown_component_at_samples": hits,
        "historical_transect_matching_columns": int(complete.sum()),
        "historical_transect_missed_x": columns[~complete].tolist(),
        "sampled_brown_components": len(set(hits) - {0}),
        "brown_samples_missed": hits.count(0),
        "olive_to_orange_intervening_columns_in_x0_114": sliver,
        "olive_tip_lower_face_y": bottom,
    }


def paint(tiles, captions):
    w, h = tiles[0].size
    canvas = Image.new("RGB", ((w + 12) * len(tiles) + 4, h + 45), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (tile, caption) in enumerate(zip(tiles, captions, strict=True)):
        x = 8 + i * (w + 12)
        draw.text((x, 3), caption, font=ImageFont.truetype("msyh.ttc", 18), fill="#19353c")
        canvas.paste(tile, (x, 36))
    return canvas


def export_faces(rows, curves, materials, palette, destination=None):
    """Assemble each material's shared edges into closed, even-odd SVG paths."""
    height, width = materials.shape
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox=f"0 0 {width} {height}",
        width=str(width),
        height=str(height),
    )
    for material in np.unique(materials):
        incident = defaultdict(list)
        pending = set()
        loops = []
        for row in rows:
            if material not in row["pair"]:
                continue
            sid = row["id"]
            path = curves[f"smooth_{sid}"]
            if row["closed"]:
                loops.append(path)
            else:
                pending.add(sid)
                for endpoint in (tuple(path[0]), tuple(path[-1])):
                    incident[endpoint].append(sid)
        while pending:
            sid = min(pending)
            path = curves[f"smooth_{sid}"]
            start = tuple(path[0])
            tail = tuple(path[-1])
            parts = [path]
            pending.remove(sid)
            while tail != start:
                sid = next(k for k in incident[tail] if k in pending)
                path = curves[f"smooth_{sid}"]
                if tuple(path[0]) != tail:
                    path = path[::-1]
                parts.append(path[1:])
                tail = tuple(path[-1])
                pending.remove(sid)
            loops.append(np.vstack(parts)[:-1])
        commands = []
        for coords in loops:
            commands.append("M " + " L ".join(f"{x:.17g},{y:.17g}" for x, y in coords) + " Z")
        ET.SubElement(
            svg,
            "path",
            id=f"material-{material}",
            fill="#" + "".join(f"{c:02x}" for c in palette[material]),
            attrib={"fill-rule": "evenodd", "d": " ".join(commands)},
        )
    path = OUT / "materials.svg" if destination is None else destination
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)
    # Check the actual decimal coordinates and closures written to disk.
    recovered, outlines = {}, []
    for element in ET.parse(path).getroot():
        material = int(element.get("id").split("-")[-1])
        for loop in element.get("d").split(" Z"):
            if not loop.strip():
                continue
            coords = np.fromstring(
                loop.strip().removeprefix("M ").replace(" L ", " ").replace(",", " "), sep=" "
            ).reshape(-1, 2)
            idx = len(outlines)
            outlines.append({"id": idx, "pair": [-1, material], "closed": True})
            recovered[f"svg_{idx}"] = coords
    np.testing.assert_array_equal(rasterize(outlines, recovered, "svg", materials), materials)


def main():
    old_meta = read(PRIOR / "metrics.json")
    assert digest(PRIOR / "curves.npz") == old_meta["output_sha256"]
    metadata = read(HISTORY / "metrics.json")
    for path, expected in read(INPUT / "lineage.json")["hashes"].items():
        assert digest(ROOT / path) == expected
    with np.load(OUT / "face_labels.npz") as f:
        exact = f["labels"]
    with np.load(INPUT / "labels.npz") as f:
        original = f["labels"]
    with np.load(PRIOR / "curves.npz") as f:
        old = dict(f)
    graph = build_crack_boundary_graph(exact)
    assert not graph.validate()
    pins = {}
    for record in ["edits.json", "corner_locks.json"]:
        for p in read(SUITE / "ph01_replay" / record)["patches"]:
            pins.setdefault(p.get("interface", p.get("segment")), []).extend(p["anchors"])
    curves, rows, kept = rebuild(graph, old, metadata["segments"], pins)
    segments = [SmoothedSegment(s, curves[f"smooth_{s.id}"], "ok", None, 0) for s in graph.segments]
    issues = SmoothedCrackGraph(graph, segments).validate()
    assert not issues, issues
    np.testing.assert_array_equal(rasterize(rows, curves, "exact", exact), exact)
    post = rasterize(rows, curves, "smooth", exact)
    pre = rasterize(metadata["segments"], old, "smooth", original)
    source = Image.open(INPUT / "denoised.png").convert("RGB")
    rgb = np.array(source)
    pal = np.array(
        [[0, 0, 0], *read(RUNS / "ph01_full_replay_01/residual/metrics.json")["palette_rgb"]]
    )
    errors = [np.linalg.norm(rgb.astype(float) - pal[g], axis=2) for g in (pre, post)]
    with np.load(PRIOR / "pixels.npz") as d:
        np.testing.assert_array_equal(pre, d["labels"])
        np.testing.assert_allclose(errors[0], d["residual_rgb_l2"], rtol=1e-6)
    repair = np.array(Image.open(INPUT / "repair_mask.png").convert("L")) != 0
    assert np.array_equal(pre[repair], post[repair])
    checks = []
    for prior_id, pts in pins.items():
        sid = kept[prior_id]
        offsets = [distance(np.array(p), curves[f"smooth_{sid}"]) for p in pts]
        assert max(offsets) < 1e-8
        checks.append(
            {
                "old": prior_id,
                "new": sid,
                "pins": pts,
                "distances_px": offsets,
                "whole_branch_equal": rows[sid]["complete_prior_branch"] == prior_id,
            }
        )
    full = (0, 0, *source.size)
    stage = [(metadata["segments"], old), (rows, curves)]
    tiles = [render(source, r, c, full, 2) for r, c in stage]
    clean = source.resize(tiles[0].size, Image.Resampling.NEAREST)
    paint([clean, *tiles], ["降噪底图", "修前 · 锁角基线", "修后 · 面归属校正"]).save(
        OUT / "whole.png"
    )
    heats = [Image.fromarray(heat(e)) for e in errors]
    tiles = [h.resize(clean.size, Image.Resampling.NEAREST) for h in heats]
    tiles.append(render(heats[1], rows, curves, full, 2))
    header = paint(tiles, ["修前残差", "修后残差", "修后残差与共享界面"])
    sheet = Image.new("RGB", (header.width, header.height + 50), "white")
    sheet.paste(header)
    sheet.paste(
        Image.fromarray(heat(np.tile(np.linspace(0, 60, 480), (12, 1)))), (120, header.height + 2)
    )
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("msyh.ttc", 16)
    pen.text((8, header.height), "RGB 色差", fill="#19353c", font=font)
    for v in (0, 5, 10, 20, 40, 60):
        pen.text(
            (120 + v * 479 / 60, header.height + 16),
            "60+" if v == 60 else str(v),
            fill="#19353c",
            font=font,
            anchor="mt",
        )
    sheet.save(OUT / "residual.png")
    early = RUNS / "ph01_repair_02" / CASE
    early_rows = read(early / "metrics.json")["segments"]
    offset = np.array(read(INPUT / "lineage.json")["crop_xyxy"][:2])
    with np.load(early / "curves.npz") as f:
        aligned_early = {f"smooth_{r['id']}": f[f"exact_{r['id']}"] - offset for r in early_rows}
    detail = []
    for box, name, scale in [((84, 0, 181, 35), "拱顶棕带", 4), ((0, 273, 62, 315), "左下接触", 6)]:
        tiles = [render(source, r, c, box, scale) for r, c in stage]
        detail.append(
            paint(
                [
                    source.crop(box).resize(tiles[0].size, Image.Resampling.NEAREST),
                    render(source, early_rows, aligned_early, box, scale),
                    *tiles,
                ],
                [name + " · 底图", "早期 SVG 局部补分版（精确边）", "修前 · 锁角版", "本轮修后"],
            )
        )
    sheet = Image.new("RGB", (max(p.width for p in detail), sum(p.height for p in detail)), "white")
    top = 0
    for p in detail:
        sheet.paste(p, (0, top))
        top += p.height
    sheet.save(OUT / "detail.png")
    boxes = {
        "whole": full,
        "crown": (84, 0, 181, 35),
        "olive_tip": (7, 285, 43, 308),
        "top_band": (0, 0, 229, 75),
        "lower_left": (0, 248, 115, 320),
    }
    traces = {name: trace_checks(g) for name, g in (("before", pre), ("after", post))}
    report = {
        "baseline_sha256": old_meta["output_sha256"],
        "exact_inputs_sha256": [digest(INPUT / "labels.npz"), digest(OUT / "face_labels.npz")],
        "trace_checks": traces,
        "changed_exact_labels": int(np.count_nonzero(original != exact)),
        "changed_delivered_labels": int(np.count_nonzero(pre != post)),
        "locked": checks,
        "interfaces_before_after": [
            sum(r["kind"] == "interface" for r in records)
            for records in (metadata["segments"], rows)
        ],
        "repair_pixels_changed": 0,
        "geometry_validation": issues,
        "regions": {
            k: {
                phase: info(g, e, box)
                for phase, g, e in zip(("before", "after"), (pre, post), errors, strict=True)
            }
            for k, box in boxes.items()
        },
    }
    np.savez_compressed(OUT / "curves.npz", **curves)
    export_faces(rows, curves, post, pal)
    report["svg_pixel_center_roundtrip_exact"] = True
    np.savez_compressed(
        OUT / "pixels.npz",
        labels=post,
        residual_rgb_l2=errors[1].astype("float32"),
        palette_rgb=pal,
    )
    for filename, obj in [("segments.json", rows), ("metrics.json", report)]:
        (OUT / filename).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    print(
        report["changed_delivered_labels"],
        report["interfaces_before_after"],
        report["regions"]["whole"]["after"]["residual"],
    )


if __name__ == "__main__":
    main()
