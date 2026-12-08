"""Post-routing comparison of fixed exact-crack/P-spline geometry on D2 and R6.

Run after evaluate.py's candidate stage with the repository Python environment:
python -B experiments/multiscene_boundary/routing_trial/geometry_check.py
"""
from dataclasses import asdict
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geoseg.api import SmoothingConfig, build_crack_boundary_graph, smooth_crack_boundary_graph
from operators import apply
from prepare import HERE, OUT, ROOT, load_json, sha


ACTIONS = ("reference", "keep", "relocate", "despike")
VIEWS = {"D2": (319, 112, 355, 136), "R6": (80, 98, 116, 122)}
# Half-pixel abscissae sample column interiors, avoiding coincidence with vertical grid cracks.
CUTS = {"D2": (339.5, 345.5), "R6": (98.5,)}


def verified(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def load_case(case, cached):
    cid = case["id"]
    if case != cached["case"]:
        raise ValueError(f"Stale candidate metadata for {cid}")
    lineage = load_json(ROOT / case["lineage"])
    for path, expected in lineage["hashes"].items():
        verified(ROOT / path, expected)
    source = verified(ROOT / lineage["denoised"], case["denoised_sha256"])
    ref = verified(ROOT / lineage["labels"], case["ref_sha256"])
    mask = verified(source.with_name("repair_mask.png"), case["mask_sha256"])
    box = case["context_bbox"]
    x0, y0, x1, y1 = box
    crop = np.s_[y0:y1, x0:x1]
    with np.load(ref) as data:
        whole = data["labels"]
    with Image.open(source) as im:
        rgb = np.asarray(im.convert("RGB"))
    with Image.open(mask) as im:
        repair = np.asarray(im.convert("L").crop(box)) > 0
    path = verified(OUT / "cases" / cid / "input.npz", cached["input_sha256"])
    with np.load(path) as data:
        initial, edit = data["labels"], data["editable"]
        np.testing.assert_array_equal(data["reference"], whole[crop])
        np.testing.assert_array_equal(data["rgb"], rgb[crop])
        np.testing.assert_array_equal(data["repair"], repair)
    left, top, right, bottom = case["bbox"]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    np.testing.assert_array_equal(edit, (xx >= left) & (xx < right) & (yy >= top) & (yy < bottom))
    folder = OUT / "candidates" / cid
    with np.load(folder / "baseline.npz") as data:
        np.testing.assert_array_equal(initial, data["labels"])
    grids = {"reference": whole[crop]}
    hashes = {}
    for action in ACTIONS[1:]:
        path = folder / f"{action}.npz"
        with np.load(path) as data:
            grid = data["labels"]
        np.testing.assert_array_equal(grid, apply(action, rgb[crop], initial, edit, repair))
        np.testing.assert_array_equal(grid[~edit | repair], initial[~edit | repair])
        hashes[action] = sha(path)
        grids[action] = grid
    return whole, rgb, grids, crop, hashes


def task_paths(labels, origin, cid, config):
    graph = build_crack_boundary_graph(labels)
    fitted = smooth_crack_boundary_graph(graph, config)
    errors = graph.validate() + fitted.validate()
    if errors:
        raise ValueError(errors)
    paths = []
    for item in fitted.segments:
        segment = item.segment
        pair = segment.labels_pair
        if segment.kind != "interface" or not (8 in pair if cid == "D2" else pair == (5, 7)):
            continue
        exact = segment.vertices + origin
        left, top, right, bottom = VIEWS[cid]
        if (exact[:, 0].max() < left or exact[:, 0].min() > right
                or exact[:, 1].max() < top or exact[:, 1].min() > bottom):
            continue
        if segment.closed or segment.branched or segment.length != len(segment.crack_ids):
            raise ValueError(f"{cid}: expected a complete open crack path at landmark")
        paths.append((exact, item.points + origin, pair, item.status))
    return paths


def measure(paths, cid, index):
    """Intersect each target polyline with the same vertical line in panel coordinates."""
    lines = [p[index] for p in paths]
    result = {}
    if cid == "D2":
        result["tip_x"] = max(line[:, 0].max() for line in lines)
    for x in CUTS[cid]:
        hits = []
        for line in lines:
            a, b = line[:-1], line[1:]
            cross = (a[:, 0] > x) != (b[:, 0] > x)
            a, b = a[cross], b[cross]
            y = a[:, 1] + (x - a[:, 0]) * (b[:, 1] - a[:, 1]) / (b[:, 0] - a[:, 0])
            hits.extend(y)
        if cid == "D2":
            expected = 0 if result["tip_x"] < x else 2
            if len(hits) != expected:
                raise ValueError(f"D2 ambiguous lens crossings at {x}: {hits}")
            result[f"width_at_{x}"] = max(hits) - min(hits) if hits else 0.0
        elif len(hits) == 1:
            result[f"y_at_{x}"] = hits[0]
        else:
            raise ValueError(f"R6 ambiguous contact at {x}: {hits}")
    return result


def tile(rgb, cid, paths):
    left, top, right, bottom = VIEWS[cid]
    scale = 8
    size = (scale * (right-left), scale * (bottom-top))
    tile = Image.fromarray(rgb[top:bottom, left:right]).resize(size, Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(tile)
    for x in CUTS[cid]:
        col = round((x-left)*scale)
        for y in range(0, size[1], 9):
            draw.line((col, y, col, y+4), fill="white")
    for idx, color, width in [(0, "#112b58", 4), (1, "#fff24b", 2)]:
        for path in paths:
            points = ((path[idx] - (left, top)) * scale).tolist()
            draw.line([tuple(p) for p in points], fill=color, width=width)
    return tile


def comparison_picture(tiles):
    board = Image.new("RGB", (1210, 588), "#fafafa")
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=17)
    draw.text((12, 8), "Fig. 5A   |   Full-panel fits on denoised RGB", fill="black", font=font)
    for col, action in enumerate(ACTIONS):
        draw.text((12+300*col, 45), action.capitalize(), fill="black", font=font)
    for row, cid in enumerate(VIEWS):
        y = 72 + row*239
        caption = ("D2   Lens boundaries  |  cuts at x = 339.5 and 345.5"
                   if cid == "D2" else "R6   Contact between labels 5 and 7  |  cut at x = 98.5")
        draw.text((12, y), caption, fill="black", font=font)
        for col, action in enumerate(ACTIONS):
            board.paste(tiles[cid, action], (12+col*300, y+26))
    for x, color, title in [(12, "#112b58", "Exact crack"), (190, "#fff24b", "Fixed spline")]:
        draw.line((x, 567, x+30, 567), fill=color, width=5)
        draw.text((x+38, 556), title, fill="black", font=font)
    draw.text((380, 556), "White dashes mark the measurement cuts. Each input pixel spans 8 display pixels.",
              fill="black", font=font)
    return board


def main():
    cache = load_json(OUT / "counterfactuals.json")
    manifest = load_json(verified(OUT / "manifest.json", cache["manifest_sha256"]))
    verified(HERE / "operators.py", cache["operator_sha256"])
    config = SmoothingConfig()
    report = {
        "scope": "Post-routing diagnostic. Candidates are independently replayed on their trial crop. "
                 "Panel fits embed just that case in the reviewed raster. Crop fits use its context box. "
                 "Reference is reviewed v6. Keep equals the trial input. Coordinates are crack-grid pixels, y down.",
        "measurements": "D2 measures rightmost lens x and vertical thickness of label 8; zero beyond tip. "
                        "R6 measures the 5/7 contact at the spike center relative to the matching reference "
                        "(exact minus exact, fit minus fit). Positive residual is downward.",
        "manifest_sha256": cache["manifest_sha256"], "operator_sha256": cache["operator_sha256"],
        "spline_config": asdict(config), "cases": {},
    }
    tiles = {}
    for cid in VIEWS:
        case = next(c for c in manifest["cases"] if c["id"] == cid)
        cached = cache["cases"][cid]
        whole, rgb, grids, crop, hashes = load_case(case, cached)
        rows = {}
        report["cases"][cid] = {
            "context_xyxy": case["context_bbox"], "input_sha256": cached["input_sha256"],
            "source_sha256": {k: case[k] for k in ("denoised_sha256", "ref_sha256", "mask_sha256")},
            "candidate_file_sha256": hashes, "results": rows,
        }
        for action, grid in grids.items():
            panel = whole.copy()
            panel[crop] = grid
            rows[action] = {"pixels_different_from_reference": int(np.count_nonzero(grid != whole[crop]))}
            for scope, labels, origin in (("panel", panel, (0, 0)), ("crop", grid, case["context_bbox"][:2])):
                paths = task_paths(labels, origin, cid, config)
                row = {"exact": measure(paths, cid, 0), "fit": measure(paths, cid, 1),
                       "landmark_paths": [{"label_pair": p[2], "status": p[3]} for p in paths]}
                rows[action][scope] = row
                if cid == "R6":
                    for stage in ("exact", "fit"):
                        row[stage]["residual_px"] = (row[stage]["y_at_98.5"]
                            - rows["reference"][scope][stage]["y_at_98.5"])
                if scope == "panel":
                    tiles[cid, action] = tile(rgb, cid, paths)
    dest = OUT / "geometry"
    dest.mkdir(exist_ok=True)
    comparison_picture(tiles).save(dest / "comparison.png")
    (dest / "measurements.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf8")
    print(dest)


if __name__ == "__main__":
    main()
