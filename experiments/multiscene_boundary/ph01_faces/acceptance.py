"""Replay the residual-first ph01 acceptance trial on the delivered pixel grids."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from geoseg.preprocessing.label_merge import merge_artifact_labels
from deliver import INPUT, OUT as REPAIRED, PRIOR, SUITE, digest, trace_checks, rebuild
from deliver import build_crack_boundary_graph, SmoothedCrackGraph, SmoothedSegment
from deliver import export_faces, rasterize

sys.path.insert(0, str(SUITE / "ph01_replay"))
from residual import heat  # noqa: E402

OUT = SUITE / "runs/ph01_acceptance_01"
WINDOWS = Path(__file__).with_name("acceptance_windows.json")
FONT = "msyh.ttc"


def before_after():
    stages = []
    for folder in [PRIOR, REPAIRED]:
        with np.load(folder / "pixels.npz") as f:
            stages.append((f["labels"], f["residual_rgb_l2"]))
    return stages


def pack(rows, headings, width=192, height=130):
    padding, label = 8, 100
    board = Image.new(
        "RGB",
        (label + len(headings) * (width + padding), 32 + len(rows) * (height + padding)),
        "white",
    )
    pen = ImageDraw.Draw(board)
    font = ImageFont.truetype(FONT, 15)
    for i, heading in enumerate(headings):
        pen.text((label + i * (width + padding), 4), heading, fill="#243a41", font=font)
    for j, (name, tiles) in enumerate(rows):
        y = 30 + j * (height + padding)
        pen.text((4, y), name, fill="#243a41", font=font)
        for i, tile in enumerate(tiles):
            tile = Image.fromarray(tile)
            scale = min(width / tile.width, height / tile.height)
            tile = tile.resize(
                (round(tile.width * scale), round(tile.height * scale)), Image.Resampling.NEAREST
            )
            board.paste(tile, (label + i * (width + padding), y))
    return board


def outline(rgb, labels):
    edge = np.zeros_like(labels, dtype=bool)
    edge[1:] |= labels[1:] != labels[:-1]
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    tile = rgb.copy()
    tile[edge] = (44, 238, 255)
    return tile


def components(grid):
    ids = np.zeros(grid.shape, int)
    rows = []
    for mat in np.unique(grid):
        cc, _ = ndi.label(grid == mat)
        for i, (ys, xs) in enumerate(ndi.find_objects(cc), 1):
            inside = cc[ys, xs] == i
            key = len(rows) + 1
            ids[ys, xs][inside] = key
            rows.append(
                dict(
                    id=key,
                    material=int(mat),
                    area=int(inside.sum()),
                    xyxy=[xs.start, ys.start, xs.stop, ys.stop],
                )
            )
    return ids, rows


def lineage(before, after):
    old, old_rows = components(before)
    new, new_rows = components(after)
    children = {r["id"]: [] for r in old_rows}
    for r in new_rows:
        pixels = new == r["id"]
        parents, counts = np.unique(old[pixels & (before == after)], return_counts=True)
        r["parents_with_same_material"] = dict(
            zip(map(int, parents), map(int, counts), strict=True)
        )
        for parent in parents:
            children[parent].append(r["id"])
    return dict(
        before=old_rows,
        after=new_rows,
        unmatched=[r["id"] for r in new_rows if not r["parents_with_same_material"]],
        splits={i: v for i, v in children.items() if len(v) > 1},
    )


def intervals(xs):
    return [
        [int(g[0]), int(g[-1])]
        for g in np.split(xs, np.flatnonzero(np.diff(xs) != 1) + 1)
        if len(g)
    ]


def lower(grid):
    interposed, unassessable = [], []
    for x, col in enumerate(grid.T):
        olive = np.flatnonzero(col[245:] == 10) + 245
        if not len(olive) or not (col[olive[-1] + 1 :] == 11).any():
            unassessable.append(x)
        elif col[olive[-1] + 1] != 11:
            interposed.append(x)
    return dict(
        third_material_x_inclusive=intervals(np.array(interposed)),
        left=sum(x < 115 for x in interposed),
        right=sum(x >= 115 for x in interposed),
        no_contact_x=unassessable,
    )


def controls(grid):
    """Cross-sections anchored visually inside the true cyan stripe and rust tongue."""
    sites = {
        "cyan": (4, [(10, 36), (30, 33), (40, 30), (64, 18), (73, 14)]),
        "tongue": (9, [(80, 210), (85, 205), (90, 200), (95, 194), (100, 189)]),
    }
    result = {}
    for name, (material, points) in sites.items():
        cc, _ = ndi.label(grid == material)
        rows = []
        for x, y in points:
            lines, _ = ndi.label(grid[:, x] == material)
            track = lines[y]
            span = np.where(lines == track)[0] if track else []
            rows.append(
                dict(x=x, y=y, id=int(grid[y, x]), component=int(cc[y, x]), width_y_px=len(span))
            )
        result[name] = rows
    return result


def split_two_contacts(labels, rgb, palette):
    cc, _ = ndi.label(labels == 9)
    majority, divided = labels.copy(), labels.copy()
    items = []
    for x, y in [(134, 283), (222, 311)]:
        assert cc[y, x] != 0
        mask = cc == cc[y, x]
        proposal = merge_artifact_labels(
            labels, min_area_frac=0, connectivity=1, artifact_mask=mask
        )
        majority[mask] = proposal[mask]
        # One supported crossing in each column. The two adjoining clean
        # materials bound the scan; the interval outside the fragment is frozen.
        for col in np.flatnonzero(mask.any(axis=0)):
            ys = np.flatnonzero(mask[:, col])
            assert (
                ys[-1] - ys[0] + 1 == len(ys)
                and labels[ys[0] - 1, col] == 10
                and labels[ys[-1] + 1, col] == 11
            )
            colors = rgb[ys, col].astype(float)
            delta = ((colors - palette[10]) ** 2 - (colors - palette[11]) ** 2).sum(axis=1)
            k = np.argmin(np.r_[0, delta.cumsum()])
            divided[ys[:k], col], divided[ys[k:], col] = 10, 11
        ys, xs = np.where(mask)
        items.append(
            dict(
                seed=[x, y],
                xyxy=[int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)],
                pixels=len(xs),
                majority_material=int(proposal[y, x]),
                divided_counts={int(k): int((divided[mask] == k).sum()) for k in (10, 11)},
                mean_rgb_l2={
                    name: float(
                        np.linalg.norm(rgb[mask].astype(float) - palette[g[mask]], axis=1).mean()
                    )
                    for name, g in [
                        ("before", labels),
                        ("majority", majority),
                        ("divided", divided),
                    ]
                },
            )
        )
    assert np.all((labels == 9) | (labels == divided))
    return majority, divided, items


def material_svg(merged, palette):
    with np.load(REPAIRED / "face_labels.npz") as f:
        exact = f["labels"].copy()
    for x in range(exact.shape[1]):
        # Use the audited pixel grid along the final lower contact only.
        y = min(np.flatnonzero(col == 10)[-1] for col in (exact[:, x], merged[:, x])) - 3
        exact[y:, x] = merged[y:, x]
    rows = json.loads((REPAIRED / "segments.json").read_text())
    locks = json.loads((REPAIRED / "metrics.json").read_text())["locked"]
    graph = build_crack_boundary_graph(exact)
    assert not graph.validate()
    with np.load(REPAIRED / "curves.npz") as f:
        curves, new_rows, kept = rebuild(graph, f, rows, {r["new"]: r["pins"] for r in locks})
        for r in locks:
            a = curves[f"smooth_{kept[r['new']]}"]
            b = f[f"smooth_{r['new']}"]
            assert np.array_equal(a, b) or np.array_equal(a, b[::-1])
    smoothed = [SmoothedSegment(s, curves[f"smooth_{s.id}"], "ok", None, 0) for s in graph.segments]
    assert not SmoothedCrackGraph(graph, smoothed).validate()
    np.testing.assert_array_equal(rasterize(new_rows, curves, "smooth", exact), merged)
    export_faces(new_rows, curves, merged, palette.astype(int), OUT / "merge_candidate.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--residual-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (old, e0), (base, e1) = before_after()
    pack(
        [("整图", [heat(e0), heat(e1)])], ["修前残差 RGB 0–60+", "修后残差 RGB 0–60+"], 458, 664
    ).save(OUT / "residual_first.png")
    if args.residual_only:
        return
    windows = json.loads(WINDOWS.read_text(encoding="utf8"))["windows"]
    boxes = {name: np.s_[y:b, x:r] for name, (x, y, r, b), _ in windows}
    boxes["wedge"] = np.s_[9:44, 155:184]
    names = dict(
        roof="拱顶棕带",
        left="左下接触",
        right_mid="下部偏右",
        right_edge="下部贴框",
        thin="青色薄带",
        tongue="锈棕薄舌",
        quiet="低残差对照",
        wedge="右上楔尖",
    )
    rgb = np.array(Image.open(INPUT / "denoised.png").convert("RGB"))
    with np.load(REPAIRED / "pixels.npz") as f:
        palette = f["palette_rgb"].astype(float)
    majority, merged, items = split_two_contacts(base, rgb, palette)
    for item in items:
        x, y = item["seed"]
        older_cc, _ = ndi.label(old == 9)
        newer_cc, _ = ndi.label(base == 9)
        np.testing.assert_array_equal(older_cc == older_cc[y, x], newer_cc == newer_cc[y, x])
        item["same_pixels_before_after"] = True
    for name in ("thin", "tongue"):
        np.testing.assert_array_equal(base[boxes[name]], merged[boxes[name]])
    stages = {"before": old, "after": base, "majority": majority, "reviewed_merge": merged}
    errors = {k: np.linalg.norm(rgb.astype(float) - palette[g], axis=2) for k, g in stages.items()}
    for name, source in [("before", e0), ("after", e1)]:
        np.testing.assert_allclose(errors[name], source, rtol=1e-6)
    visuals = [heat(e0), heat(e1), rgb, outline(rgb, old), outline(rgb, base)]
    pack(
        [(names[k], [v[box] for v in visuals]) for k, box in boxes.items()],
        ["修前残差", "修后残差", "降噪底图", "修前分界", "修后分界"],
    ).save(OUT / "windows.png")
    pack(
        [(names["wedge"], [v[boxes["wedge"]] for v in visuals[2:]])],
        ["降噪底图", "锁角版", "面归属修后"],
        232,
        280,
    ).save(OUT / "wedge.png")
    cuts = [
        rgb,
        outline(rgb, base),
        outline(rgb, majority),
        outline(rgb, merged),
        heat(errors["reviewed_merge"]),
    ]
    pack(
        [(names[k], [v[boxes[k]] for v in cuts]) for k in ["right_mid", "right_edge"]],
        ["降噪底图", "面修后基线", "邻居多数合并", "按色界合并", "合并残差 0–60+"],
        215,
        145,
    ).save(OUT / "right_merge.png")
    pack(
        [("整图", [rgb, outline(rgb, old), outline(rgb, base), outline(rgb, merged)])],
        ["降噪底图", "锁角版", "面归属修后", "两处合并候选"],
        229,
        332,
    ).save(OUT / "whole.png")
    by_stage = {}
    for name, g in stages.items():
        t = trace_checks(g)
        by_stage[name] = dict(
            cc_count=len(components(g)[1]),
            roof_hits=t["historical_transect_matching_columns"],
            roof_pieces=t["sampled_brown_components"],
            lower=lower(g),
            controls=controls(g),
            mean_rgb_l2=float(errors[name].mean()),
        )
    assert np.array_equal(base != merged, (base == 9) & (merged != 9))
    assert by_stage["reviewed_merge"]["controls"] == by_stage["after"]["controls"]
    assert not (base[boxes["quiet"]] != merged[boxes["quiet"]]).any()
    assert not (base[boxes["wedge"]] != merged[boxes["wedge"]]).any()
    assert np.array_equal(base[:280], merged[:280])
    repair_mask = np.array(Image.open(INPUT / "repair_mask.png").convert("L")) != 0
    assert np.array_equal(base[repair_mask], merged[repair_mask])
    material_svg(merged, palette)
    np.savez_compressed(
        OUT / "merge_candidate.npz",
        labels=merged,
        residual_rgb_l2=errors["reviewed_merge"].astype("float32"),
    )
    report = dict(
        inputs_sha256={
            str(f.relative_to(SUITE)): digest(f)
            for f in (
                PRIOR / "pixels.npz",
                REPAIRED / "pixels.npz",
                INPUT / "denoised.png",
                WINDOWS,
            )
        },
        before_after_lineage=lineage(old, base),
        after_merge_lineage=lineage(base, merged),
        stages=by_stage,
        reviewed_fragments=items,
        svg_roundtrip_exact=True,
        locked_branches_preserved=5,
        candidate_changed_pixels=int((base != merged).sum()),
        quiet_changed_before_after=int((old[boxes["quiet"]] != base[boxes["quiet"]]).sum()),
    )
    (OUT / "measurements.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
