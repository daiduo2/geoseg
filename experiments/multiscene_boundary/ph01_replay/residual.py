"""Whole-panel colour residual from saved shared curves, probed at pixel centres."""

import argparse
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from replay import CASE, HERE, OUT, ROOT, digest, read, render


def rasterize(rows, curves, prefix, base):
    # Count ray crossings for each of the two materials incident on every edge.
    h, w = base.shape
    events = np.zeros((int(base.max()) + 1, h, w + 1), dtype=np.uint8)
    for row in rows:
        points = curves[f"{prefix}_{row['id']}"]
        if row["closed"]:
            points = np.vstack((points, points[0]))
        for p, q in zip(points[:-1], points[1:]):
            if p[1] > q[1]:
                p, q = q, p
            lo, hi = np.ceil(np.array([p[1], q[1]]) - 0.5).astype(int).clip(0, h)
            if lo == hi:
                continue
            ys = np.arange(lo, hi)
            x = p[0] + (ys + 0.5 - p[1]) * (q[0] - p[0]) / (q[1] - p[1])
            xs = np.ceil(x - 0.5).astype(int).clip(0, w)
            for label in row["pair"]:
                if label >= 0:
                    events[label, ys, xs] ^= 1
    inside = np.cumsum(events[:, :, :w], axis=2) % 2
    assert (inside.sum(axis=0) == 1).all(), "Ambiguous or uncovered pixel centre"
    return inside.argmax(axis=0)


LEVELS = [0, 5, 10, 20, 40, 60]
COLORS = [[12, 10, 31], [44, 22, 85], [96, 34, 117], [181, 55, 93],
          [248, 147, 60], [255, 247, 175]]


def heat(values):
    return np.uint8(np.rint(np.stack([np.interp(values, LEVELS, ch)
                                      for ch in np.array(COLORS).T], axis=-1)))


def stats(values):
    return {"pixels": int(values.size), "mean": float(values.mean()),
            "p95": float(np.percentile(values, 95)), "max": float(values.max())} if values.size else {}


def review_windows(dst, rgb, solid, raw_heat, err, post, palette, rows, curves, repair):
    picks = read(HERE/"residual_windows.json")
    windows = picks["priority_windows"] + [picks["low_residual_control"]]
    nearest = np.min([np.linalg.norm(rgb.astype(float)-p, axis=2) for p in palette[1:]], axis=0)
    extra = (err-nearest).clip(min=0)
    tile_w, tile_h = 263, 154
    canvas = Image.new("RGB", (90+4*tile_w, 43+len(windows)*tile_h), "white")
    pen = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("msyh.ttc", 18)
    for col, title in enumerate(["残差", "降噪底图", "底图 + 补后边界", "分区重建"]):
        pen.text((90+col*tile_w, 5), title, font=font, fill="#20343c")
    results = []
    source = Image.fromarray(rgb)
    for i, window in enumerate(windows):
        box = window["bbox"]
        x,y,r,b = box
        roi = np.s_[y:b, x:r]
        scale = min((tile_w-10)/(r-x), (tile_h-10)/(b-y))
        dims = (round((r-x)*scale), round((b-y)*scale))
        overlay = render(source, rows, curves, box, 5)
        views = [raw_heat.crop(box), source.crop(box), overlay, Image.fromarray(solid).crop(box)]
        name = f"W{i+1}" if i < len(windows)-1 else "对照"
        top = 40+i*tile_h
        pen.text((8,top), name, font=font, fill="#20343c")
        for col, im in enumerate(views):
            method = Image.Resampling.LANCZOS if col==2 else Image.Resampling.NEAREST
            canvas.paste(im.resize(dims, method), (90+col*tile_w, top))
        results.append({"window":name, "bbox":box, "residual":stats(err[roi]),
                        "excess_over_nearest_palette_rgb":stats(extra[roi]),
                        "repair_pixels":int(repair[roi].sum()), "materials":np.unique(post[roi]).tolist()})
    canvas.save(dst/"windows.png")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heat-only", action="store_true", help="Write the unmarked first-pass input.")
    options = parser.parse_args()
    replay = read(OUT/"metrics.json")
    path = ROOT/replay["curve_source"]
    edited = OUT/"curves_after.npz"
    assert digest(edited) == replay["after_sha256"] and digest(path) == replay["before_sha256"]
    folder = path.parent.parent/"inputs"/CASE
    lineage = read(folder/"lineage.json")
    for key in ("denoised.png", "labels.npz", "repair_mask.png"):
        p = folder/key
        assert digest(p) == lineage["hashes"][p.relative_to(ROOT).as_posix()]
    rgb = np.array(Image.open(folder/"denoised.png").convert("RGB"))
    with np.load(folder/"labels.npz") as data:
        base = data["labels"]
    repair = np.array(Image.open(folder/"repair_mask.png").convert("L")) != 0
    rows = read(path.parent/"metrics.json")["segments"]
    palette = np.zeros((int(base.max())+1, 3), dtype=np.uint8)
    for label in np.unique(base):
        palette[label] = np.rint(np.median(rgb[base == label], axis=0)).astype(np.uint8)
    dst = OUT/"residual"
    dst.mkdir(exist_ok=True)
    with np.load(path) as before, np.load(edited) as after:
        np.testing.assert_array_equal(rasterize(rows, after, "exact", base), base)
        pre = rasterize(rows, before, "smooth", base)
        post = rasterize(rows, after, "smooth", base)
        solid = palette[post]
        err = np.linalg.norm(rgb.astype(float) - solid, axis=2)
        err_pre = np.linalg.norm(rgb.astype(float) - palette[pre], axis=2)
        raw_heat = Image.fromarray(heat(err))
        raw_heat.save(dst/"heat.png")
        if options.heat_only:
            return
        size = (base.shape[1]*2, base.shape[0]*2)
        tiles = [im.resize(size, Image.Resampling.NEAREST) for im in
                 (Image.fromarray(rgb), Image.fromarray(solid), raw_heat)]
        tiles.append(render(raw_heat, rows, after, (0, 0, *raw_heat.size), 2))
        windows = review_windows(dst, rgb, solid, raw_heat, err, post, palette, rows, after, repair)
    np.savez_compressed(dst/"pixels.npz", labels=post, reconstruction_rgb=solid,
                        residual_rgb_l2=err.astype("float32"), repair_mask=repair)
    sheet = Image.new("RGB", (4*(size[0]+12)+4, size[1]+104), "white")
    dr = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("msyh.ttc", 20)
    for i, (tile, title) in enumerate(zip(tiles[2:]+tiles[:2], ["颜色残差", "同一残差 + 补后边界（青）",
                                                                "降噪底图", "补后分区代表色重建"])):
        x = 8+i*(size[0]+12)
        dr.text((x, 4), title, fill="#20343c", font=font)
        sheet.paste(tile, (x, 37))
    y = size[1]+49
    bar = np.linspace(0, 60, 480)
    sheet.paste(Image.fromarray(heat(np.tile(bar, (14, 1)))), (134,y))
    dr.text((8,y-7), "RGB 色差", fill="#20343c", font=font)
    for level in LEVELS:
        dr.text((134+level*479/60,y+14), str(level) if level<60 else "60+", fill="#20343c",font=font,anchor="mt")
    dr.text((660,y-7), "像素逐一比较；亮色表示材料代表色与降噪底图差异大。", fill="#20343c",font=font)
    sheet.save(dst/"whole.png")
    report = {"baseline_sha256": replay["input_hashes"], "curve_sha256": digest(edited),
              "rule": "Median RGB by original label, fixed across stages. Euclidean RGB distance on 0..255 channels; display capped at 60, statistics uncapped.",
              "palette_rgb": palette[1:].tolist(), "after": stats(err), "before": stats(err_pre),
              "windows": windows,
              "after_outside_repair": stats(err[~repair]), "after_inside_repair": stats(err[repair]),
              "changed_pixel_centers_from_before": int(np.count_nonzero(pre != post)),
              "at_or_above_display_cap": int((err >= 60).sum())}
    (dst/"metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print(report["before"], report["after"], report["changed_pixel_centers_from_before"])


if __name__ == "__main__":
    main()
