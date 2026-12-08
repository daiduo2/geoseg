"""Known-reference stress test for real contact recovery versus colour fidelity."""

import json
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.color import rgb2lab

from geoseg.core.image_ops import row_median_filter, adaptive_blur
from run_lab import ROOT, OUT, LEVELS, quantize, reconstruction, edge_image, dump
from adaptive import candidates

sys.path.insert(0, str(ROOT))
from experiments.synthetic_benchmark.colormaps import map_array


def main():
    out = OUT / "known_reference"
    out.mkdir(parents=True, exist_ok=True)
    h, w = 120, 240
    y, x = np.indices((h, w))
    top = 36 + 8 * np.sin(x / 39)
    lens = ((x - 122) / 65) ** 2 + ((y - 66) / 8) ** 2 < 1
    ribbon = (x > 45) & (x < 198) & (abs(y - 95 - 3 * np.sin(x / 18)) <= 2)
    truth = np.where(y < top, 1, 2)
    truth[lens] = 3
    truth[ribbon] = 4
    true_edges = edge_image(truth)
    dtruth = ndi.distance_transform_edt(~true_edges)
    vals = np.array([0, 0.31, 0.57, 0.618, 0.656])
    t = np.linspace(0, 1, 1025)
    bar = map_array(t, "viridis")
    tree = cKDTree(rgb2lab(bar[None])[0])
    rows = []
    sheet = Image.new("RGB", (w * 3, (h + 24) * 4), "white")
    pen = ImageDraw.Draw(sheet)
    for seed in range(8):
        rng = np.random.default_rng(seed)
        shift = (seed - 3.5) / 64
        # Same geology, changing palette alignment and correlated within-unit texture.
        field = vals[truth] + shift
        noise = ndi.gaussian_filter(rng.normal(size=(h, w)), 1.8)
        noise = 0.009 * noise / noise.std() + 0.006 * np.sin(x / 9 + y / 14)
        observed = map_array(field + noise, "viridis")
        rgb = adaptive_blur(row_median_filter(observed, 5), sigma=0.5)
        _, indices = tree.query(rgb2lab(rgb).reshape(-1, 3))
        axis = t[indices].reshape(h, w)
        if seed == 4:
            for j, (name, im) in enumerate(
                [
                    ("known materials", map_array(field, "viridis")),
                    ("observed after denoising", rgb),
                    ("known contacts", np.uint8(true_edges) * 255),
                ]
            ):
                sheet.paste(Image.fromarray(im), (j * w, 24))
                pen.text((j * w, 3), name, fill="black")
        partitions = {}
        for k in LEVELS:
            labels = quantize(axis, k)
            partitions[str(k)] = (labels, reconstruction(rgb, labels))
        for k, (labels, recon, _) in candidates(rgb, axis, np.zeros((h, w), bool)).items():
            partitions[k] = (labels, recon)
        for slot, (k, (labels, recon)) in enumerate(partitions.items(), 3):
            edge = edge_image(labels)
            dist = ndi.distance_transform_edt(~edge)
            pre = float((dtruth[edge] <= 1.5).mean()) if edge.any() else 0
            rec = float((dist[true_edges] <= 1.5).mean())
            row = {
                "seed": seed,
                "k": k,
                "precision": pre,
                "recall": rec,
                "f1": 2 * pre * rec / (pre + rec) if pre + rec else 0,
                "lens_recall": float((dist[true_edges & ndi.binary_dilation(lens)] <= 1.5).mean()),
                "ribbon_recall": float(
                    (dist[true_edges & ndi.binary_dilation(ribbon)] <= 1.5).mean()
                ),
                "interior_false_edge_px": int((edge & (dtruth > 1.5)).sum()),
                "rgb_l2": float(np.linalg.norm(rgb.astype(float) - recon, axis=2).mean()),
            }
            rows.append(row)
            if seed == 4:
                left, up = (slot % 3) * w, (slot // 3) * (h + 24)
                overlay = rgb.copy()
                overlay[edge] = (255, 244, 244)
                sheet.paste(Image.fromarray(overlay), (left, up + 24))
                pen.text((left, up + 3), f"K={k}", fill="black")
    sheet.save(out / "known_contacts.png")
    mean = {
        k: {
            f: float(np.mean([r[f] for r in rows if r["k"] == k]))
            for f in rows[0]
            if f not in ("seed", "k")
        }
        for k in partitions
    }
    dump(
        out / "metrics.json",
        {
            "truth": "four units, major interface, lens up to 16 px and ribbon about 4 px; tolerance 1.5px, 8 shifts/noise seeds",
            "rows": rows,
            "means": mean,
        },
    )
    print(json.dumps(mean, indent=2))


if __name__ == "__main__":
    main()
