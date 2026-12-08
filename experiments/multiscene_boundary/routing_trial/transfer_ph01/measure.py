"""Measure frozen PH01 counterfactuals. Run with uv run --locked --isolated python -B."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

TRIAL = Path(__file__).resolve().parents[1]
BASE = TRIAL.parent
ROOT = BASE.parents[1]
OUT = BASE / "runs/routing_trial/transfer_ph01_01"
sys.path.insert(0, str(TRIAL))
import evaluate as v1
from operators import apply
from geoseg.api import SmoothingConfig, build_crack_boundary_graph, smooth_crack_boundary_graph

BOXES = {"spike": (156, 252, 199, 284), "tip": (7, 288, 52, 310)}
ACTIONS = ("keep", "despike", "relocate")
SPIKE_X = range(175, 180)
TIP_X = range(13, 30)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def grid_hash(grid):
    return hashlib.sha256(np.ascontiguousarray(grid).tobytes()).hexdigest()


def exact_spike(grid):
    top, bottom = BOXES["spike"][1::2]
    hits = []
    for x in SPIKE_X:
        above, below = grid[top-1:bottom, x], grid[top:bottom+1, x]
        pair = ((above == 9) & (below == 10)) | ((above == 10) & (below == 9))
        hits.append([dict(y=int(top+i), above=int(above[i]), below=int(below[i]))
                     for i in np.flatnonzero(pair)])
    return hits


def fit_spike(grid, config):
    """Use the full-panel, fixed fit and vertical polyline cuts from geometry_check."""
    graph = build_crack_boundary_graph(grid)
    fitted = smooth_crack_boundary_graph(graph, config)
    errors = graph.validate() + fitted.validate()
    hits = [[] for _ in SPIKE_X]
    statuses = {}
    for item in fitted.segments:
        if item.segment.labels_pair != (9, 10):
            continue
        pts = item.points
        if item.segment.closed:
            pts = np.vstack([pts, pts[0]])
        a, b = pts[:-1], pts[1:]
        for col, found in zip(SPIKE_X, hits):
            x = col + 0.5
            cut = (a[:, 0] > x) != (b[:, 0] > x)
            p, q = a[cut], b[cut]
            ys = p[:, 1] + (x-p[:, 0]) * (q[:, 1]-p[:, 1]) / (q[:, 0]-p[:, 0])
            local = ys[(ys >= BOXES["spike"][1]) & (ys <= BOXES["spike"][3])]
            if local.size:
                found.extend(local.tolist())
                statuses[str(item.segment.id)] = item.status
    return {"hits_y": hits, "segment_status": statuses, "validation_errors": errors}


def spike_delta(values, reference):
    diffs = [None if a is None or b is None else a-b for a, b in zip(values, reference)]
    return {"y": values, "residual_y_px": diffs, "center_residual_px": diffs[2],
            "max_abs_residual_px": None if None in diffs else max(map(abs, diffs))}


def exact_y(hits):
    return [h[0]["y"] if len(h) == 1 and h[0]["above"] == 9 else None for h in hits]


def fit_y(measurement):
    return [h[0] if len(h) == 1 and not measurement["validation_errors"] else None
            for h in measurement["hits_y"]]


def olive_anchor(reference):
    cc, _ = ndimage.label(reference == 10)
    largest = 1 + np.argmax(np.bincount(cc.ravel())[1:])
    stable = cc == largest
    x, y, r, b = BOXES["tip"]
    stable[y:b, x:r] = False
    return tuple(map(int, np.unravel_index(np.argmax(ndimage.distance_transform_edt(stable)), cc.shape)))


def tip_profile(grid, anchor):
    cc, n = ndimage.label(grid == 10)
    require(cc[anchor] > 0, "Olive band anchor missing")
    main = cc == cc[anchor]
    faces = []
    for x in TIP_X:
        rows = np.flatnonzero(main[294:, x]) + 294
        faces.append(int(rows[-1])+1 if rows.size else None)
    left = {}
    for y in (300, 301):
        cols = np.flatnonzero(main[y, TIP_X]) + TIP_X.start
        left[str(y)] = int(cols[0]) if cols.size else None
    roughness = sum(abs(a-b) for a, b in zip(faces, faces[1:]) if a is not None and b is not None)
    return {"lower_face_y": faces, "leftmost_x_by_cell_row": left,
            "thickness_below_grid_y298_at_x18_5": int(main[298:, 18].sum()),
            "connected_olive_cells_below_y298_in_profile": int(main[298:, TIP_X].sum()),
            "olive_components_full_frame_4connected": n, "profile_total_variation_px": roughness}


def tip_change(cur, ref):
    faces, old = cur["lower_face_y"], ref["lower_face_y"]
    lost = [x for x, a, b in zip(TIP_X, faces, old) if a is None and b is not None]
    shorter = [x for x, a, b in zip(TIP_X, faces, old) if a is not None and b is not None and a < b]
    lateral = {row: None if a is None or b is None else a-b
               for row, a in cur["leftmost_x_by_cell_row"].items()
               for b in [ref["leftmost_x_by_cell_row"][row]]}
    vanished = [row for row, x in cur["leftmost_x_by_cell_row"].items()
                if x is None and ref["leftmost_x_by_cell_row"][row] is not None]
    return {"absent_columns": lost, "shallower_columns": shorter, "left_edge_delta_px": lateral,
            "rows_lost": vanished,
            "tip_lost_below_y298": cur["connected_olive_cells_below_y298_in_profile"] == 0,
            "any_measured_truncation": bool(lost or shorter or vanished or
                any(d is not None and d > 0 for d in lateral.values()) or
                cur["thickness_below_grid_y298_at_x18_5"] < ref["thickness_below_grid_y298_at_x18_5"])}


def topology(grid, target):
    counts = {}
    for a, b, rim in ((grid[1:], grid[:-1], target[1:] | target[:-1]),
                      (grid[:, 1:], grid[:, :-1], target[:, 1:] | target[:, :-1])):
        mask = rim & (a != b)
        pairs = np.sort(np.column_stack([a[mask], b[mask]]), axis=1)
        for (i, j), n in zip(*np.unique(pairs, axis=0, return_counts=True)):
            key = f"{i}/{j}"
            counts[key] = counts.get(key, 0) + int(n)
    return counts


def assess(kind, data, whole, rgb, mask, meta, config):
    left, top, right, bottom = meta["context_xyxy"]
    crop = np.s_[top:bottom, left:right]
    ref, init = data["reference"], data["initial"]
    edit, repair = data["editable"], data["repair"]
    x, y, r, b = BOXES[kind]
    yy, xx = np.mgrid[top:bottom, left:right]
    np.testing.assert_array_equal(data["origin"], [left, top])
    np.testing.assert_array_equal(meta["editable_xyxy"], BOXES[kind])
    np.testing.assert_array_equal(edit, (xx >= x) & (xx < r) & (yy >= y) & (yy < b))
    require(edit.dtype == repair.dtype == bool, "Expected Boolean masks")
    np.testing.assert_array_equal(repair, mask[crop])
    np.testing.assert_array_equal(ref, whole[crop])
    np.testing.assert_array_equal(data["rgb"], rgb[crop])
    expected = ref.copy()
    if kind == "spike":
        shift = np.maximum(0, 9 - 3*np.abs(xx-177))
        expected[edit] = whole[yy[edit]-shift[edit], xx[edit]]
    np.testing.assert_array_equal(init, expected)
    target = edit & ~repair
    np.testing.assert_array_equal(init[~target], ref[~target])
    grids = {action: data[action] for action in ACTIONS}
    baseline = v1.geometry(init, ref, target)
    palette = v1.palette_for(rgb[crop], init, grids)
    result = {"context_xyxy": meta["context_xyxy"], "edit_xyxy": BOXES[kind],
              "case_sha256": meta["input_sha256"], "baseline_geometry": baseline,
              "palette_rgb": {k: v.tolist() for k, v in palette.items()},
              "reference_grid_sha256": grid_hash(ref), "initial_grid_sha256": grid_hash(init),
              "outcomes": {}}
    if kind == "tip":
        anchor = olive_anchor(whole)
        original_tip = tip_profile(whole, anchor)
        result.update(anchor_xy=anchor[::-1], columns=list(TIP_X), reference=original_tip)
    else:
        raw = exact_spike(whole)
        fitted = fit_spike(whole, config)
        result.update(cuts_x=[x+0.5 for x in SPIKE_X], reference={"exact_hits": raw, "fit": fitted})
    all_pixels = np.ones_like(edit)
    for action, grid in grids.items():
        v1.validate_labels(grid, ref.shape)
        np.testing.assert_array_equal(grid, apply(action, rgb[crop], init, edit, repair))
        changed = grid != init
        qa = {"changed_pixels": int(changed.sum()), "target_changed": int(changed[target].sum()),
              "immutable_changed": int(changed[~target].sum()), "repair_changed": int(changed[repair].sum()),
              "outside_editable_changed": int(changed[~edit].sum()),
              "same_partition": not changed.any() or v1.area_error(grid, init, all_pixels) == 0}
        require(qa["immutable_changed"] == 0, f"{kind}/{action} modified frozen pixels")
        score = v1.geometry(grid, ref, target)
        _, _, solid, overlay = v1.color_images(rgb[crop], grid, palette)
        panel = whole.copy()
        panel[crop] = grid
        row = {"grid_sha256": grid_hash(grid), "strict_v1": v1.judge(kind, action, score, baseline, qa),
               "geometry": score, "qa": qa, "raw_reference_different_in_window": int((grid[edit]!=ref[edit]).sum()),
               "target_solid_l2": v1.stats(solid[target]), "target_overlay_l2": v1.stats(overlay[target]),
               "contact_counts_in_window": topology(grid, edit)}
        if kind == "tip":
            tip = tip_profile(panel, anchor)
            row["tip"] = {**tip, **tip_change(tip, original_tip)}
        else:
            hits = exact_spike(panel)
            fit = fit_spike(panel, config)
            row["exact"] = {"hits": hits, **spike_delta(exact_y(hits), exact_y(raw))}
            row["fit"] = {**fit, **spike_delta(fit_y(fit), fit_y(fitted))}
        result["outcomes"][action] = row
    return result


def main():
    hashes = {}

    def verify(path, expected=None):
        key = path.relative_to(ROOT).as_posix()
        actual = v1.digest(path)
        require(expected is None or actual == expected, f"SHA-256 mismatch: {key}")
        hashes[key] = actual
        return path

    manifest = v1.read_json(verify(OUT / "manifest.json"))
    name = manifest["panel"]
    current = v1.read_json(verify(BASE / "current_cases.json"))["cases"][name]
    folder = BASE / "runs" / current / "inputs" / name
    lineage_path = folder / "lineage.json"
    require(lineage_path == ROOT / manifest["lineage"], "Wrong active PH01 lineage")
    line = v1.read_json(verify(lineage_path))
    for path, checksum in line["hashes"].items():
        verify(ROOT / path, checksum)
    source = verify(ROOT / line["denoised"], manifest["denoised_sha256"])
    with Image.open(source) as image:
        rgb = np.array(image.convert("RGB"))
    with Image.open(verify(folder / "repair_mask.png", manifest["repair_sha256"])) as image:
        mask = np.asarray(image.convert("L")) > 0
    with np.load(verify(ROOT / line["labels"], manifest["reference_sha256"])) as archive:
        whole = archive["labels"]
    verify(TRIAL / "operators.py", manifest["frozen_operator_sha256"])
    verify(TRIAL / "evaluate.py")
    verify(Path(__file__).resolve())
    config = SmoothingConfig()
    report = {"panel": name, "coordinates": "Denoised panel grid. Pixel (x,y) spans [x,x+1) by [y,y+1).",
              "rules": v1.RULES, "palette_basis": "Per-context median denoised RGB on the routing-time initial labels, including the spike perturbation. Frozen across actions.",
              "spike": "One 9-above-10 crossing per cut within y=252..284. Null for ambiguous cuts. "
                       "Full-panel fit uses the same cuts and its own fitted clean reference.",
              "tip": "4-connected olive from a fixed frozen anchor in the largest reviewed label-10 band. "
                     "Face is deepest occupied row + 1 from y=294. Thickness counts occupied cells from y=298. "
                     "Leftmost x is a cell index within columns 13..29. Small reviewed 9/11 slivers may "
                     "contribute to strict pixel disagreement; local geometry is assessed independently.",
              "spline_config": asdict(config), "cases": {}, "sha256": hashes}
    for kind in BOXES:
        meta = manifest["sites"][kind]
        path = verify(OUT / "cases" / f"{kind}.npz", meta["input_sha256"])
        with np.load(path, allow_pickle=False) as data:
            report["cases"][kind] = assess(kind, data, whole, rgb, mask, meta, config)
    for path, checksum in hashes.items():
        require(v1.digest(ROOT / path) == checksum, f"Input changed: {path}")
    dest = OUT / "metrics.json"
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(dest)


if __name__ == "__main__":
    main()
