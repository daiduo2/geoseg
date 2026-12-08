"""Measure archived relocation grids on the original edit windows. Run with uv run --locked --isolated python -B."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy import ndimage

TRIAL = Path(__file__).resolve().parents[1]
ROOT = TRIAL.parents[2]
RUNS = TRIAL.parent / "runs/routing_trial"
OUT = RUNS / "local_relocation_01"
sys.path.insert(0, str(TRIAL))
import evaluate as v1
from transfer_ph01 import measure as ph


CASES = {"fig_spike": "R6", "fig_tip": "D2", "ph_spike": "spike", "ph_tip": "tip"}
ACTIONS = ("keep", "whole", "local")
count = np.count_nonzero


def checked(path, expected):
    if v1.digest(path) != expected:
        raise ValueError(f"Digest mismatch: {path}")
    return path


def bbox(mask, origin):
    y, x = np.nonzero(mask)
    if not len(x):
        return None
    return [int(x.min()+origin[0]), int(y.min()+origin[1]),
            int(x.max()+origin[0]+1), int(y.max()+origin[1]+1)]


def cracks(grid, start, end):
    a, b = grid[start], grid[end]
    return a, b, a != b


def differs(first, second):
    a, b, present = first
    c, d, other = second
    return (present != other) | (present & other & ((a != c) | (b != d)))


def edge_counts(data, grid, center):
    """Compare elementary cracks; the two incident cells define each region."""
    init, ref = data["initial"], data["reference"]
    edit, repair, local = (data[k] for k in ("editable", "repair", "local_mask"))
    ox, oy = data["origin"]
    target = edit & ~repair
    damaged = init != ref
    x = np.arange(grid.shape[1]) + ox
    result = {}
    for direction, start, end, dx, dy in (
        ("horizontal", np.s_[:-1, :], np.s_[1:, :], 0, 1),
        ("vertical", np.s_[:, :-1], np.s_[:, 1:], 1, 0),
    ):
        old, new, clean = (cracks(g, start, end) for g in (init, grid, ref))
        moved, wrong, was_wrong = differs(old, new), differs(new, clean), differs(old, clean)
        incident = target[start] | target[end]
        scopes = {
            "v1_incident": incident,
            "outside_damaged_pixels": incident & ~(damaged[start] | damaged[end]),
            "local_mask_seam": local[start] ^ local[end],
            "editable_rim": edit[start] ^ edit[end],
            "repair_seam_in_target": incident & (repair[start] ^ repair[end]),
        }
        if center is not None:
            inside = target & (abs(x-center) <= 2)
            scopes["five_columns"] = inside[start] & inside[end]
            for flank, condition in (("left", x < center-2), ("right", x > center+2)):
                side = target & condition
                scopes[flank+"_flank"] = side[start] & side[end]
                scopes[flank+"_five_seam"] = ((side[start] & inside[end]) |
                                               (inside[start] & side[end]))
        for name, mask in scopes.items():
            stats = {
                "sites": int(count(mask)),
                "added": int(count(mask & new[2] & ~old[2])),
                "removed": int(count(mask & old[2] & ~new[2])),
                "relabeled": int(count(mask & old[2] & new[2] & moved)),
                "altered": int(count(mask & moved)),
                "wrong_vs_reference": int(count(mask & wrong)),
                "introduced_errors": int(count(mask & wrong & ~was_wrong)),
                "corrected_errors": int(count(mask & was_wrong & ~wrong)),
            }
            if "seam" in name or name == "editable_rim":
                # Preserve every residual, including inherited errors, for an exact replay.
                stats["residual_examples"] = [
                    {"xy": [int(ox+i+dx), int(oy+j+dy)],
                     "initial": [int(old[0][j,i]), int(old[1][j,i])],
                     "outcome": [int(new[0][j,i]), int(new[1][j,i])],
                     "reference": [int(clean[0][j,i]), int(clean[1][j,i])]}
                    for j, i in np.argwhere(mask & wrong)
                ]
            result.setdefault(name, {})[direction] = stats
    return result


def spike_profile(grid, origin, editable, center, pair):
    _, top, _, bottom = bbox(editable, origin)
    ox, oy = origin
    hits = []
    for x in range(center-2, center+3):
        col = grid[:, x-ox]
        crossing = ((col[:-1] == pair[0]) & (col[1:] == pair[1])) | (
                    (col[:-1] == pair[1]) & (col[1:] == pair[0]))
        ys = np.flatnonzero(crossing) + oy + 1
        hits.append([{"y": int(y), "above": int(col[y-oy-1]), "below": int(col[y-oy])}
                     for y in ys if top <= y <= bottom])
    values = [h[0]["y"] if len(h) == 1 and h[0]["above"] == pair[0] else None for h in hits]
    return {"hits": hits, "y": values}


def fig_tip_profile(grid, origin):
    # Label 8 is the lens in this archived context. Preserve islands/gaps in the row lists.
    lens = grid == 8
    ox, oy = origin
    box = bbox(lens, origin)
    face = box[2] if box else None
    cols = [339, 345]
    if face is not None:
        cols.append(face-1)
    rows = {str(x): (np.flatnonzero(lens[:, x-ox])+oy).tolist() for x in cols}
    return {"tip_x": face, "rows_by_cell_x": rows, "width_at_339.5": len(rows["339"]),
            "width_at_345.5": len(rows["345"]),
            "last_occupied_slice_thickness": len(rows[str(face-1)]) if box else 0}


def ph_tip_reader(manifest, data):
    line = v1.read_json(ROOT / manifest["lineage"])
    with np.load(checked(ROOT / line["labels"], manifest["reference_sha256"])) as archive:
        panel = archive["labels"]
    anchor = ph.olive_anchor(panel)
    x, y = data["origin"]
    h, w = data["initial"].shape
    crop = np.s_[y:y+h, x:x+w]
    np.testing.assert_array_equal(panel[crop], data["reference"])

    def profile(grid):
        full = panel.copy()
        full[crop] = grid
        result = ph.tip_profile(full, anchor)
        faces = result["lower_face_y"]
        deepest = max((f for f in faces if f is not None), default=None)
        result.update(columns=list(ph.TIP_X), deepest_face_y=deepest,
                      terminal_columns=[i for i, f in zip(ph.TIP_X, faces)
                                        if deepest is not None and f == deepest])
        return result
    return profile


def measure_case(name, data, ph_manifest):
    init, ref, rgb, origin = (data[k] for k in ("initial", "reference", "rgb", "origin"))
    edit, repair, local = (data[k] for k in ("editable", "repair", "local_mask"))
    for mask in (edit, repair, local):
        if mask.dtype != bool or mask.shape != init.shape:
            raise ValueError(f"{name}: invalid mask")
    target = edit & ~repair
    if np.any(local & ~target):
        raise ValueError(f"{name}: local mask extends outside eligible pixels")
    damaged = init != ref
    grids = {k: data[k] for k in ACTIONS}
    for grid in [init, ref, *grids.values()]:
        v1.validate_labels(grid, init.shape)
    np.testing.assert_array_equal(grids["keep"], init)
    palette = v1.palette_for(rgb, init, grids)
    baseline = v1.geometry(init, ref, target)
    case = {"origin": origin.tolist(), "edit_xyxy": bbox(edit, origin),
            "eligible_pixels": int(count(target)), "repair_pixels_in_edit": int(count(edit & repair)),
            "local_mask_pixels": int(count(local)), "local_mask_xyxy": bbox(local, origin),
            "damaged_pixels": int(count(damaged)), "baseline_geometry": baseline, "outcomes": {}}
    kind = name.split("_")[1]
    center = None
    if kind == "spike":
        center, pair = (98, (5, 7)) if name == "fig_spike" else (177, (9, 10))
        cols = np.arange(init.shape[1])+origin[0]
        np.testing.assert_array_equal(np.unique(np.where(damaged)[1]+origin[0]), np.arange(center-2, center+3))
        if np.any(damaged & ~target):
            raise ValueError(f"{name}: injection outside eligible pixels")
        left, _, right, _ = case["edit_xyxy"]
        case.update(columns=list(range(center-2, center+3)), pair=pair,
                    flank_columns_inclusive={"left": [left, center-3], "right": [center+3, right-1]})
        def profile(grid):
            return spike_profile(grid, origin, edit, center, pair)
    elif name == "fig_tip":
        def profile(grid):
            return fig_tip_profile(grid, origin)
    else:
        profile = ph_tip_reader(ph_manifest, data)
    original = case["reference_landmark"] = profile(ref)
    for action, grid in grids.items():
        moved = grid != init
        wrong = grid != ref
        qa = {"changed_pixels": int(count(moved)), "immutable_changed": int(count(moved & ~target)),
              "repair_changed": int(count(moved & repair)), "outside_edit_changed": int(count(moved & ~edit)),
              "outside_local_mask_changed": int(count(moved & ~local)),
              "same_partition": v1.area_error(grid, init, np.ones_like(edit)) == 0}
        geom = v1.geometry(grid, ref, target)
        overlay = v1.color_images(rgb, grid, palette)[3]
        movement = {"bbox_xyxy": bbox(moved, origin),
                    "outside_damaged_pixels": int(count(moved & ~damaged)),
                    "corrected_damaged_pixels": int(count(damaged & ~wrong)),
                    "remaining_damaged_pixels": int(count(damaged & wrong)),
                    "max_distance_to_damage_px": (float(ndimage.distance_transform_edt(~damaged)[moved].max())
                                                  if moved.any() and damaged.any() else None)}
        edges = edge_counts(data, grid, center)
        landmark = profile(grid)
        if center is not None:
            landmark.update(ph.spike_delta(landmark["y"], original["y"]))
            for side, which in (("left", cols < center-2), ("right", cols > center+2)):
                flank = target & which
                movement[side+"_flank"] = {"pixels": int(count(flank)), "changed": int(count(flank & moved)),
                                          "bbox_xyxy": bbox(flank & moved, origin)}
        if name == "ph_tip":
            landmark.update(ph.tip_change(landmark, original))
        case["outcomes"][action] = {
            "strict_v1": v1.judge(kind, action, geom, baseline, qa), "geometry": geom,
            "overlay_l2": v1.stats(overlay[target]), "qa": qa, "movement": movement,
            "raw_wrong_in_edit": int(count(wrong & edit)), "edges": edges, "landmark": landmark,
            "frozen_ok": qa["immutable_changed"] == 0 and (action != "local" or qa["outside_local_mask_changed"] == 0),
        }
    return case


def verify_archive(name, data, case, meta, prior):
    """Verify against pre-existing inputs, grids and numerical results, independently of the operator."""
    cid = CASES[name]
    fig = name.startswith("fig_")
    if fig:
        replay = prior["replay"]["cases"][cid]
        folder = RUNS / "v1"
        source = checked(folder / "cases" / cid / "input.npz", replay["input_sha256"])
        old = prior["v1"]["cases"][cid]["outcomes"]
        old_geometry = prior["fig_geometry"]["cases"][cid]
        origin = old_geometry["context_xyxy"][:2]
    else:
        site = prior["ph_manifest"]["sites"][cid]
        source = checked(RUNS / "transfer_ph01_01/cases" / f"{cid}.npz", site["input_sha256"])
        old = prior["ph_metrics"]["cases"][cid]["outcomes"]
        origin = site["context_xyxy"][:2]
    np.testing.assert_array_equal(origin, data["origin"])
    if source != ROOT / meta["source_npz"] or v1.digest(source) != meta["source_sha256"]:
        raise ValueError(f"{name}: source mismatch")
    paths = {"input": source.relative_to(ROOT).as_posix()}
    with np.load(source, allow_pickle=False) as arr:
        for key in ("rgb", "initial", "editable", "repair", "reference"):
            np.testing.assert_array_equal(data[key], arr["labels" if key == "initial" and fig else key])
        for action, previous in (("keep", "keep"), ("whole", "relocate")):
            row = case["outcomes"][action]
            score = old[previous]
            if fig:
                path = folder / "candidates" / cid / f"{previous}.npz"
                with np.load(checked(path, replay["saved_candidate_file_sha256"][previous])) as archive:
                    np.testing.assert_array_equal(archive["labels"], data[action])
                paths[action] = path.relative_to(ROOT).as_posix()
                exact = old_geometry["results"][previous]["panel"]["exact"]
                landmark = row["landmark"]
                if cid == "R6":
                    np.testing.assert_equal(landmark["y"][2], exact["y_at_98.5"])
                else:
                    for key in exact:
                        np.testing.assert_equal(landmark[key], exact[key])
                overlay = score["color"]["target"]["overlay_l2"]
                status = score["status"]
            else:
                np.testing.assert_array_equal(arr[previous], data[action])
                exact = score["exact"] if cid == "spike" else score["tip"]
                for key, value in exact.items():
                    np.testing.assert_equal(row["landmark"][key], value)
                overlay = score["target_overlay_l2"]
                status = score["strict_v1"]
            np.testing.assert_equal(row["geometry"], score["geometry"])
            np.testing.assert_equal(row["strict_v1"], status)
            for key in overlay:
                np.testing.assert_allclose(row["overlay_l2"][key], overlay[key], rtol=1e-6)
    return {"sources": paths, "keep_and_whole_grid_equal": True,
            "strict_v1_geometry_overlay_and_archived_exact_landmarks_match": True}


def main():
    prior = {key: v1.read_json(RUNS / path) for key, path in (
        ("replay", "postselect_01/replay.json"), ("v1", "v1/counterfactuals.json"),
        ("fig_geometry", "v1/geometry/measurements.json"),
        ("ph_manifest", "transfer_ph01_01/manifest.json"), ("ph_metrics", "transfer_ph01_01/metrics.json"))}
    manifest = v1.read_json(OUT / "manifest.json")
    report = {"schema_version": 1, "manifest_sha256": v1.digest(OUT / "manifest.json"),
              "measurement_sha256": v1.digest(Path(__file__)), "v1_rules": v1.RULES,
              "definitions": {
                  "coords": "Panel cell (x,y) spans [x,x+1) by [y,y+1); y increases downward. Boxes are half-open.",
                  "score": "Full original editable non-repair target. Denoised RGB, v1 median palette and rounded 50% overlay.",
                  "damage": "Exact initial != reference pixels. Movement is outcome != initial in the entire context.",
                  "flanks": "Eligible cells in the original edit window strictly left/right of the five injected columns. Both incident cells must be in the same flank. Five-seams join a flank to the five eligible columns.",
                  "edges": "Horizontal cracks have above/below cells; vertical cracks have left/right cells. xy is the top/left grid vertex. Added, removed, relabeled and altered compare to initial. A changed ordered label pair at an existing crack counts once. Noncracks are equal regardless of their common ID.",
                  "seams": "Exactly one incident cell in local_mask or editable, respectively. Outside-damage edges touch the eligible target with neither incident cell damaged. Scope counts may overlap.",
                  "spike": "Grid y of the single ordered pair crossing per column within the original window including its rim. Signed residual versus clean reference; ambiguous crossing is null.",
                  "fig_tip": "Right face of label 8 in the lens context. Thickness counts its cells at the fixed cuts and last occupied column.",
                  "ph_tip": "Original S1 connected label-10 anchor and profile across x=13..29. Deepest face is last occupied row+1 from y=294. Terminal columns attain that deepest face. Thickness counts cells from y=298 at x=18.5.",
              }, "cases": {}}
    for name in CASES:
        meta = manifest["cases"][name]
        path = checked(OUT / "cases" / f"{name}.npz", meta["npz_sha256"])
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        case = measure_case(name, data, prior["ph_manifest"])
        case["input_sha256"] = meta["npz_sha256"]
        case["archive_verification"] = verify_archive(name, data, case, meta, prior)
        report["cases"][name] = case
    v1.save_json(OUT / "metrics.json", report)
    print(OUT / "metrics.json")


if __name__ == "__main__":
    main()
