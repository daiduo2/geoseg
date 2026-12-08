"""Replay a visual selection of connected colour bands on the three continuous sections."""

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.measure import label

from run_lab import OUT, ROOT, boundaries, dump, edge_arrays, edge_image

DEST = OUT.parent / "continuous_review"
SITE = ROOT / "deliverables/geoseg_mvp_20261209"
# Clicks on the M32 overlay, in denoised panel coordinates. Each picks a whole
# connected child. Keeping whole components prevents rectangular patch seams.
PICKS = {
    "p0": [(404, 47), (422, 56), (250, 5), (266, 5)],
    "p1": [(246, 66), (458, 4), (469, 3), (504, 65), (445, 66)],
    "p2": [(167, 108), (153, 159), (181, 147), (218, 140), (766, 8)],
}
# These seeds sit on clusters of short contours around repaired marks in the
# 32-level view. Restore their complete connected M16 ancestor to avoid seams.
ROLLBACK = {"p0": [(88,152), (305,158)], "p1": [(372,159)], "p2": [(392,129)]}
NOTES = {
    "p0": "旧三档把左上深蓝舌与底部深蓝体连成一片，也抹平了右侧青带和顶部暖带的过渡。16 档恢复两片蓝色之间的较浅通道，再细分顶部与右侧能横向追踪的色带。中左部插值斑的闭环留待判断。",
    "p1": "旧四档把上下两团深蓝和中间较浅的鞍部涂成同色。16 档已能分开蓝团，再保留上方蓝团的较深内核，以及右上暖色向青色过渡中的长色带。下部点状内圈与修补痕相邻，本轮冻结。",
    "p2": "旧四档能画出左下浅青色向上的凸起，却丢了弯顶两翼的深浅变化。沿凸起两侧及右上暖色带局部细分。中央深蓝带右端有斜向修补痕，冻结其登记窗口。",
}


def component_map(labels):
    return label(labels, background=-1, connectivity=1)


def heat(error):
    v = np.clip(error / 48, 0, 1)
    return np.uint8(255 * np.stack([np.minimum(1, 2*v), np.maximum(0, 2*v-1), np.zeros_like(v)], -1))


def inline(rgb):
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def run(key, windows):
    name = "newimage_" + key
    folder = OUT / name
    rgb = np.asarray(Image.open(folder / "input.png").convert("RGB"))
    np.testing.assert_array_equal(rgb, np.asarray(Image.open(SITE / name / "panel.png")))
    repair = np.asarray(Image.open(folder / "repair_mask.png")) > 0
    observed = ~ndi.binary_dilation(repair, iterations=3)
    with np.load(SITE / name / "labels.npz") as old:
        coarse = old["labels"]
        original = old["palette_rgb"][coarse].astype(np.uint8)
    with np.load(folder / "M16/result.npz") as start, np.load(folder / "M32/result.npz") as end:
        medium, medium_rgb = start["labels"], start["rgb"]
        fine, fine_rgb = end["labels"], end["rgb"]
    np.testing.assert_array_equal((fine-1)//2+1, medium)
    parts = component_map(fine)
    audit_ids = [int(parts[y, x]) for x, y in PICKS[key]]
    selected = np.isin(parts, audit_ids)
    local = np.where(selected, fine + 16, medium)
    rendered = np.where(selected[:, :, None], fine_rgb, medium_rgb)
    x, y, right, bottom = windows["repair"]["bbox"]
    assert not selected[y:bottom, x:right].any()
    np.testing.assert_array_equal(local[~selected], medium[~selected])
    np.testing.assert_array_equal(rendered[~selected], medium_rgb[~selected])
    for before, after, upper in zip(edge_arrays(medium), edge_arrays(local), edge_arrays(fine)):
        assert not (before & ~after).any() and not (after & ~upper).any()
    dest = DEST / name
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "local.npz", labels=local, rgb=rendered, frozen=~selected)
    parents = component_map(medium)
    rollback = np.isin(parents, [parents[y,x] for x,y in ROLLBACK[key]])
    guarded = np.where(rollback, medium + 32, fine)
    guarded_rgb = np.where(rollback[:,:,None], medium_rgb, fine_rgb)
    np.testing.assert_array_equal(guarded[~rollback], fine[~rollback])
    np.testing.assert_array_equal(guarded_rgb[~rollback], fine_rgb[~rollback])
    for before, after, upper in zip(edge_arrays(medium), edge_arrays(guarded), edge_arrays(fine)):
        assert not (before & ~after).any() and not (after & ~upper).any()
    np.savez_compressed(dest / "fine_guarded.npz", labels=guarded, rgb=guarded_rgb, frozen=~rollback)
    decision = dict(picks_xy=PICKS[key], components32=audit_ids, excluded_window=[x,y,right,bottom],
                    frozen_fraction=float((~selected).mean()), frozen_changes=0,
                    selected_halo_pixels=int((selected & ~observed).sum()), notes=NOTES[key])
    decision["rollback_from32"] = dict(seeds_xy=ROLLBACK[key], changed_fraction=float(rollback.mean()),
                                      frozen_changes=0)
    arrays = {"现有 MVP": (coarse, original), "全图 16 档": (medium, medium_rgb),
              "16 档起步，局部加细": (local, rendered), "全图 32 档": (fine, fine_rgb),
              "32 档起步，局部合回": (guarded, guarded_rgb)}
    rows, metrics = [], {}
    for title, (ids, colours) in arrays.items():
        error = np.linalg.norm(rgb.astype(np.float32)-colours, axis=2)
        areas = np.bincount(component_map(ids).ravel())[1:]
        metrics[title] = dict(observed_mean=float(error[observed].mean()),
                              selected_observed_mean=float(error[selected & observed].mean()),
                              components=len(areas), tiny=int((areas<16).sum()),
                              edge_length=boundaries(ids, np.ones_like(observed)))
        lines = rgb.copy()
        lines[edge_image(ids)] = [36, 30, 59]
        rows.append((title, [inline(colours), inline(lines), inline(heat(error))]))
    audit = Image.fromarray((rgb * np.where(selected[:,:,None], 1.0, .42)).astype(np.uint8))
    ImageDraw.Draw(audit).rectangle((x, y, right-1, bottom-1), outline="#ffcf59", width=2)
    dump(dest / "audit.json", {**decision, "metrics":metrics})
    return dict(source=inline(rgb), mask=inline(np.array(audit)), rows=rows,
                rollback=inline((rgb*np.where(rollback[:,:,None], 1., .42)).astype(np.uint8)),
                note=NOTES[key], metrics=metrics)


def main():
    review = json.loads(Path(__file__).with_name("reviewer.json").read_text(encoding="utf8"))
    cases = {key: run(key, review["scenes"][key.upper()]["windows"]) for key in PICKS}
    template = Path(__file__).with_name("continuous_review.html").read_text(encoding="utf8")
    (DEST / "review.html").write_text(template.replace("/*DATA*/", json.dumps(cases, ensure_ascii=False)), encoding="utf8")


if __name__ == "__main__":
    main()
