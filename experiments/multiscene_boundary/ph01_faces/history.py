"""Rebuild the ph01 history plate and measurements from archived pixel grids and curves."""

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SUITE = Path(__file__).resolve().parents[1]
ROOT = SUITE.parents[1]
RUNS = SUITE / "runs"
DST = RUNS / "ph01_face_repair_01"
sys.path.insert(0, str(SUITE / "ph01_replay"))
from residual import rasterize  # noqa: E402 - shared pixel-centre renderer in sibling experiment

CASE = "ph01_page8_panel3"
CROP = (28, 0, 257, 332)
TOP = (0, 0, 229, 75)
LOW = (0, 248, 115, 320)
CURATED = ROOT / "validation/curated"
JPG = CURATED / "images" / f"{CASE}.jpg"
OLD = CURATED / "labels" / f"{CASE}.npz"
# Manually traced inside the lower dark-brown roof stripe on the denoised RGB.
# Fixed for all versions; breaks on this transect need not sever a 2-D face.
ROOF = [
    (0, 55),
    (15, 54),
    (25, 51),
    (35, 45),
    (45, 38),
    (55, 32),
    (65, 26),
    (75, 21),
    (85, 17),
    (95, 14),
    (110, 12),
    (120, 10),
    (130, 8),
    (145, 8),
    (155, 9),
    (160, 12),
    (165, 17),
    (170, 25),
    (180, 35),
    (195, 43),
    (215, 49),
    (228, 52),
]
# The higher stripe exits the frame near the crest. Measure its flanks separately.
UPPER = [
    [(0, 26), (20, 24), (35, 21), (50, 15), (65, 8), (80, 2), (90, 1)],
    [(170, 3), (180, 10), (195, 15), (210, 19), (228, 22)],
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path):
    return path.relative_to(ROOT).as_posix()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_grid(path):
    with np.load(path) as data:
        return data["labels"]


def crop(a, box):
    x, y, r, b = box
    return a[y:b, x:r]


def align(grid):
    if grid.shape == (335, 258):
        return crop(grid, CROP)
    assert grid.shape == (332, 229)
    return grid


def colors(rgb, base):
    table = np.zeros((int(base.max()) + 1, 3), np.uint8)
    for label in np.unique(base):
        table[label] = np.rint(np.median(rgb[base == label], axis=0))
    return table


def error(rgb, reconstruction):
    return np.linalg.norm(rgb.astype(float) - reconstruction, axis=2)


def stats(values):
    return {
        "mean": round(float(values.mean()), 5),
        "p95": round(float(np.percentile(values, 95)), 5),
    }


def spans(mask):
    padded = np.r_[False, mask, False]
    return np.flatnonzero(np.diff(padded)).reshape(-1, 2).tolist()


def probe(grid, line, material):
    xs = np.arange(line[0][0], line[-1][0] + 1)
    ys = np.rint(np.interp(xs, *np.array(line).T)).astype(int)
    return grid[ys, xs] == material


def measure(grid, rgb, clean, base, old):
    palette = colors(clean, base)
    common = error(clean, palette[grid])
    native = error(rgb, colors(rgb, base)[grid])
    brown, olive, orange = (0, 5, 6) if old else (3, 10, 11)
    roof_match = probe(grid, ROOF, brown)
    # Probe each column below the main olive layer in the lower-left window.
    # Its first long olive run can be followed down to the first basal orange.
    insertions = []
    for x in range(LOW[2]):
        col = grid[LOW[1] : LOW[3], x]
        olive_runs = spans(col == olive)
        start, end = max(olive_runs, key=lambda run: run[1] - run[0])
        ends = np.flatnonzero(col[end:] == orange)
        insertions.append(int(ends[0]) if len(ends) else -1)
    return {
        "class_pixel_counts": dict(
            zip(map(str, np.unique(grid)), np.unique(grid, return_counts=True)[1].tolist())
        ),
        "common_clean_rgb_l2": {
            name: stats(crop(common, box))
            for name, box in [("whole", (0, 0, 229, 332)), ("roof", TOP), ("lower_left", LOW)]
        },
        "own_input_rgb_l2": stats(native),
        "common_palette_rgb": palette.tolist(),
        "roof_brown_id": brown,
        "roof_matching_columns": int(roof_match.sum()),
        "roof_miss_x_intervals_half_open": spans(~roof_match),
        "upper_stripe_left_right_matching_columns": [
            int(probe(grid, line, brown).sum()) for line in UPPER
        ],
        "lower_left_no_orange_x_intervals_half_open": spans(np.array(insertions) < 0),
        "lower_left_interposed_columns": int((np.array(insertions) > 0).sum()),
        "lower_left_interposed_pixels": sum(max(0, n) for n in insertions),
        "lower_left_interposed_x_intervals_half_open": spans(np.array(insertions) > 0),
        "x60_rows_287_to_295": grid[287:296, 60].tolist(),
        "sample_ids": [int(grid[y, x]) for x, y in [(7, 146), (7, 185), (7, 223), (7, 254)]],
    }


def edge_view(clean, grid):
    rgb = clean.copy()
    edge = np.zeros(grid.shape, bool)
    edge[1:] |= grid[1:] != grid[:-1]
    edge[:, 1:] |= grid[:, 1:] != grid[:, :-1]
    rgb[edge] = (40, 224, 251)
    return rgb


def plate(columns):
    width = 241
    sheet = Image.new("RGB", (len(columns) * width + 12, 738), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    small = ImageFont.load_default(size=14)
    draw.text(
        (10, 8),
        "ph01 / Page 8, panel 3    |    Same 229 x 332 field    |    Whole-panel fills use per-label median RGB on the common denoised crop.",
        font=font,
        fill="black",
    )
    for i, (title, whole, detail) in enumerate(columns):
        x = 10 + i * width
        draw.text((x, 42), title, font=font, fill="#143a4d")
        sheet.paste(Image.fromarray(whole), (x, 68))
        sheet.paste(Image.fromarray(crop(detail, TOP)), (x, 449))
        zoom = Image.fromarray(crop(detail, LOW)).resize((230, 144), Image.Resampling.NEAREST)
        sheet.paste(zoom, (x, 573))
    draw.text(
        (10, 420),
        "Roof, y = 0..74   |   Cyan marks a label change. All label overlays use the identical denoised RGB background.",
        font=small,
        fill="black",
    )
    draw.text(
        (10, 543),
        "Lower left, x = 0..114 and y = 248..319   |   2x nearest-neighbour. Follow the olive-to-orange contact below the hook.",
        font=small,
        fill="black",
    )
    sheet.save(DST / "history.png")


def main():
    DST.mkdir(parents=True, exist_ok=True)
    raw = np.array(Image.open(JPG).convert("RGB").crop(CROP))
    manifest = next(
        row
        for row in map(
            json.loads, (CURATED / "manifest.jsonl").read_text(encoding="utf8").splitlines()
        )
        if row["panel_id"] == CASE
    )
    assert (
        sha(JPG) == manifest["files"]["image_sha256"]
        and sha(OLD) == manifest["files"]["labels_sha256"]
    )
    fixture = ROOT / manifest["image_crop"]["source"]
    x, y, w, h = manifest["image_crop"]["box"]
    with Image.open(fixture) as page:
        original = page.convert("RGB").crop((x, y, x + w, y + h))
    encoded = io.BytesIO()
    original.save(encoded, format="JPEG", quality=92)
    regenerated = np.array(Image.open(io.BytesIO(encoded.getvalue())))
    np.testing.assert_array_equal(crop(regenerated, CROP), raw)
    den = [RUNS / f"denoised_0{i}" / "inputs" / CASE for i in (1, 2, 3)]
    clean = np.array(Image.open(den[-1] / "denoised.png").convert("RGB"))
    mask = np.asarray(Image.open(den[-1] / "repair_mask.png")) != 0
    early = ROOT / "runs" / manifest["labels"]
    report = {
        "case": CASE,
        "crop_xyxy_half_open": CROP,
        "page_crop_xywh": [x, y, w, h],
        "page_png_sha256": sha(fixture),
        "curated_jpg_sha256": sha(JPG),
        "earliest": {
            "upstream": rel(early),
            "upstream_present": early.is_file(),
            "curated": rel(OLD),
            "sha256": sha(OLD),
            "manifest": rel(CURATED / "manifest.jsonl"),
            "recovery_commit": "https://github.com/daiduo2/geoseg/commit/f534713c7cbf5ee8b874fd591f5a09173c2c186f",
            "recovery_utc": "2026-10-18T14:45:42Z",
            "git_label_blob": "4f62abb99acd076222bb6ca1a9f891b624bbc522",
            "limits": "June 19/20 references in manifest are project-session evidence, not a date on this label file. No independent earlier panel3 label found in local runs or upstream main path history. agent_review is page-level; page004/011 and 3d_schematic panel3 are different inputs.",
        },
        "input_difference": {
            "raw_vs_clean_rgb_l2": stats(error(raw, clean)),
            "changed_rgb_pixels": int(np.any(raw != clean, axis=2).sum()),
            "T4_mask_pixels": int(mask.sum()),
            "raw_svg_crop_xyxy": read(RUNS / "ph01_repair_02/default/input.json")["crop_xyxy"],
            "denoising": "T4 filled along row, row median size 5, adaptive blur before retracing. Old SVG uses unfiltered JPG with one extra column and three extra rows.",
        },
        "metric": "RGB Euclidean (0..255 per channel), median per label fitted over the full aligned field including ID 0. Common column uses clean RGB for fit and evaluation, own-input column uses each native RGB. Smooth and replay keep palette of their generating exact labels. These are re-rendered diagnostic colours.",
        "roof_probe_xy": ROOF,
        "upper_flank_probes_xy": UPPER,
        "roof_roi": TOP,
        "lower_left_roi": LOW,
        "lower_left_rule": "For x=0..114 count pixels after the longest olive run in y=248..319 and before the first basal orange. A positive gap adds a contact; does not count the upper hook.",
        "sample_xy": [[7, 146], [7, 185], [7, 223], [7, 254]],
        "sample_clean_rgb": clean[[146, 185, 223, 254], 7].tolist(),
        "sample_raw_rgb": raw[[146, 185, 223, 254], 7].tolist(),
        "generators": [
            "scripts/dev/build_curated_examples.py",
            "experiments/svg_vectorization/run_ph01_vector_repair.py",
            rel(SUITE / "run_denoised.py"),
            rel(SUITE / "ph01_replay/residual.py"),
            rel(SUITE / "ph01_replay/corner_pass.py"),
        ],
        "visual_read": [
            "旧棕带两侧边缘较单一，峰部仍被竖纹切到。降噪版在浅青与深棕附近出现短平行轮廓，在右肩形成窄夹面。",
            "左下橄榄层的上肩和下端在底图均可见。旧标签有折返，橄榄底部基本只接橙色。降噪版在部分列插入过渡标签，造成两条近邻边。",
            "curated 合并两翼浅紫与灰紫，也合并中下部灰褐与锈棕；原 JPG 上的 SVG 回填仅拆开前一组。降噪 01 在中下部仍缺大块灰褐，02/03 恢复灰褐与锈棕的分界。",
        ],
        "stages": {},
        "denoise_inputs": {},
    }
    if early.is_file():
        np.testing.assert_array_equal(load_grid(early), load_grid(OLD))
    columns = [("Curated JPG", raw, raw)]

    def stage(name, path, grid, rgb, base, old, title=None):
        grid, base = align(grid), align(base)
        values = measure(grid, rgb, clean, base, old)
        report["stages"][name] = {"artifact": rel(path), "sha256": sha(path), **values}
        if title:
            columns.append((title, colors(clean, base)[grid], edge_view(clean, grid)))

    def smooth_stage(run, base, rgb, old):
        archive = RUNS / run / CASE
        path = archive / "curves.npz"
        rows = read(archive / "metrics.json")["segments"]
        with np.load(path) as curves:
            np.testing.assert_array_equal(rasterize(rows, curves, "exact", base), base)
            smooth = rasterize(rows, curves, "smooth", base)
        stage(run + "/smooth", path, smooth, rgb, base, old)
        return smooth

    oldest = load_grid(OLD)
    stage("curated", OLD, oldest, raw, oldest, True, "Curated labels")
    ext = read(RUNS / "extension_01" / CASE / "metrics.json")
    assert ext["inputs"] == {rel(JPG): sha(JPG), rel(OLD): sha(OLD)}
    report["extension_01_inputs"] = ext["inputs"]
    smooth_stage("extension_01", oldest, raw, True)
    for run, variant in [
        ("ph01_repair_01", "repair"),
        ("ph01_repair_01", "repair_aligned"),
        ("ph01_repair_02", "repair_aligned"),
    ]:
        path = RUNS / run / variant / "labels.npz"
        grid = load_grid(path)
        diff = grid != oldest
        assert np.all(oldest[diff] == 2) and np.all(grid[diff] == 7)
        stage(
            f"{run}/{variant}",
            path,
            grid,
            raw,
            grid,
            True,
            "Raw SVG 02 aligned" if run.endswith("02") else None,
        )
        report["stages"][f"{run}/{variant}"]["retagged_2_to_7"] = int(diff.sum())
    np.testing.assert_array_equal(
        grid, load_grid(RUNS / "ph01_repair_replay/repair_aligned/labels.npz")
    )
    report["raw_svg_replay_matches_02"] = True
    smooth_stage("ph01_repair_02", grid, raw, True)
    columns.append(("Denoised RGB", clean, clean))
    previous = None
    for i, folder in enumerate(den, 1):
        name = folder.parents[1].name
        lineage = read(folder / "lineage.json")
        assert tuple(lineage["crop_xyxy"]) == CROP
        for key, digest in lineage["hashes"].items():
            assert sha(ROOT / key) == digest
        np.testing.assert_array_equal(np.asarray(Image.open(folder / "denoised.png")), clean)
        np.testing.assert_array_equal(np.asarray(Image.open(folder / "repair_mask.png")) != 0, mask)
        assignment = read(folder / "face_assignment.json")
        report["denoise_inputs"][name] = {
            "files": lineage["hashes"],
            "svg_faces": len(assignment["face_labels"]),
        }
        path = folder / "labels.npz"
        base = load_grid(path)
        stage(name, path, base, clean, base, False, f"Denoised 0{i} exact")
        if previous is not None:
            ys, xs = np.nonzero(base != previous)
            report["stages"][name]["changed_from_previous_exact"] = {
                "pixels": int(xs.size),
                "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)],
            }
        previous = base
        smooth = smooth_stage(name, base, clean, False)
    for run, filename in [
        ("ph01_full_replay_01", "residual/pixels.npz"),
        ("ph01_corner_pass_01", "pixels.npz"),
    ]:
        path = RUNS / run / filename
        grid = load_grid(path)
        stage(
            run,
            path,
            grid,
            clean,
            base,
            False,
            "Pre-repair corner pass" if run.startswith("ph01_corner") else None,
        )
        with np.load(path) as archive:
            np.testing.assert_allclose(
                error(clean, colors(clean, base)[grid]), archive["residual_rgb_l2"], rtol=1e-6
            )
        report["stages"][run]["changed_from_previous_smooth"] = int(
            np.count_nonzero(smooth != grid)
        )
        smooth = grid
    plate(columns)
    (DST / "history.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
