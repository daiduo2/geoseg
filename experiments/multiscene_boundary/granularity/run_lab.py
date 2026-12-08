"""Compare nested uniform bins, spatial filtering and frozen local refinement."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2lab
from skimage.measure import label as components

from geoseg.modules.visual_audit.color_residual import compute_label_representative_colors

HERE = Path(__file__).resolve().parent
SUITE = HERE.parent
ROOT = SUITE.parents[1]
OUT = SUITE / "runs" / "granularity_lab" / "v1"
PANELS = ("newimage_p1", "newimage_p0", "newimage_p2")
LEVELS = (4, 8, 16, 32, 64)


def dump(file, data):
    file.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def inputs():
    images, masks = {}, {}
    manifest = json.loads((SUITE / "current_cases.json").read_text())
    for panel in PANELS:
        lineage = SUITE / "runs" / manifest["cases"][panel] / "inputs" / panel / "lineage.json"
        info = json.loads(lineage.read_text())
        clean = ROOT / info["denoised"]
        repair = clean.with_name("repair_mask.png")
        for f in (clean, repair):
            if digest(f) != info["hashes"][f.relative_to(ROOT).as_posix()]:
                raise ValueError(f"Changed input: {f}")
        images[panel] = np.asarray(Image.open(clean).convert("RGB"))
        masks[panel] = np.asarray(Image.open(repair).convert("L")) > 0
        case = OUT / panel
        case.mkdir(exist_ok=True, parents=True)
        Image.fromarray(images[panel]).save(case / "input.png")
        Image.fromarray(masks[panel]).save(case / "repair_mask.png")
        dump(
            case / "source.json",
            {
                "lineage": lineage.relative_to(ROOT).as_posix(),
                "clean_sha": digest(clean),
                "repair_sha": digest(repair),
                "original_crop": info["crop_xyxy"],
            },
        )
    return images, masks


def quantize(axis, k):
    return 1 + np.minimum(k - 1, np.floor(np.clip(axis, 0, 1) * k).astype(np.int32))


def reconstruction(rgb, labels):
    palette = np.zeros((int(labels.max()) + 1, 3), np.uint8)
    for i, rep in compute_label_representative_colors(labels, rgb).items():
        palette[i] = rep["median_rgb"]
    return palette[labels]


def edge_arrays(labels):
    return labels[:, 1:] != labels[:, :-1], labels[1:] != labels[:-1]


def edge_image(labels):
    h, v = edge_arrays(labels)
    img = np.zeros(labels.shape, dtype=bool)
    img[:, 1:] |= h
    img[1:] |= v
    return img


def fit_stats(a):
    if not a.size:
        return {"mean": None, "p90": None}
    return {"mean": float(a.mean()), "p90": float(np.percentile(a, 90))}


def boundaries(labels, zone):
    h, v = edge_arrays(labels)
    return int((h & zone[:, 1:] & zone[:, :-1]).sum() + (v & zone[1:] & zone[:-1]).sum())


def record(panel, method, rgb, repair, labels, recon, notes):
    folder = OUT / panel / method
    folder.mkdir(exist_ok=True, parents=True)
    if labels.min() < 0 or recon.dtype != np.uint8 or recon.shape != rgb.shape:
        raise ValueError(f"Invalid candidate: {method}")
    near = ndi.binary_dilation(repair, iterations=3)
    zones = {"all": np.ones_like(repair), "observed": ~near, "repair_halo": near}
    residual = np.linalg.norm(rgb.astype(np.float32) - recon, axis=2)
    delta = np.linalg.norm(rgb2lab(rgb) - rgb2lab(recon), axis=2)
    # Use the unblended solid colour partition when measuring reconstruction.
    # The visual half-blend is also stored; its norm is scaled by alpha (plus rounding).
    overlay = np.rint((rgb.astype(float) + recon) / 2).astype(np.uint8)
    overlay_residual = np.linalg.norm(rgb.astype(np.float32) - overlay, axis=2)
    cc = components(labels, connectivity=1, background=-1)
    areas = np.bincount(cc.ravel())[1:]
    zone_stats = {}
    for name, z in zones.items():
        edge_len = boundaries(labels, z)
        zone_stats[name] = {
            "pixels": int(z.sum()),
            "rgb": fit_stats(residual[z]),
            "delta_e": fit_stats(delta[z]),
            "blend_rgb": fit_stats(overlay_residual[z]),
            "edges": edge_len,
            "edges_per_1000px": float(1000 * edge_len / max(1, z.sum())),
        }
    metrics = {
        "panel": panel,
        "method": method,
        "actual_labels": len(np.unique(labels)),
        "components": len(areas),
        "tiny_components_lt16px": int((areas < 16).sum()),
        "zones": zone_stats,
        "algorithm": notes,
    }
    dump(folder / "metrics.json", metrics)
    np.savez_compressed(
        folder / "result.npz",
        labels=labels,
        rgb=recon,
        rgb_l2=residual,
        delta_e76=delta.astype(np.float32),
        overlay_l2=overlay_residual,
    )
    Image.fromarray(recon).save(folder / "reconstruction.png")
    Image.fromarray(overlay).save(folder / "overlay.png")
    edged = rgb.copy()
    edge = edge_image(labels)
    edged[edge] = (rgb[edge].astype(float) * 0.35 + np.array([255, 248, 225]) * 0.65).astype(
        np.uint8
    )
    Image.fromarray(edged).save(folder / "edges.png")
    # Fixed RGB L2 range 0..48 for ALL panels/methods.
    v = np.clip(residual / 48, 0, 1)
    heat = np.stack([np.minimum(1, 2 * v), np.maximum(0, 2 * v - 1), np.zeros_like(v)], axis=2)
    Image.fromarray(np.uint8(255 * heat)).save(folder / "residual.png")
    print(
        panel, method, metrics["actual_labels"], len(areas), round(residual.mean(), 2), flush=True
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["uniform", "adaptive", "summary"], required=True)
    args = ap.parse_args()
    if args.stage == "summary":
        export_table()
        return
    images, masks = inputs()
    if args.stage == "uniform":
        from color_axis import coordinates

        axes, metadata = coordinates(images, masks)
        dump(OUT / "axis.json", metadata)
    for panel, rgb in images.items():
        repair = masks[panel]
        if args.stage == "uniform":
            axis = np.asarray(axes[panel], dtype=np.float32)
            if (
                axis.shape != repair.shape
                or not np.all(np.isfinite(axis))
                or axis.min() < 0
                or axis.max() > 1
            ):
                raise ValueError(panel)
            np.save(OUT / panel / "axis.npy", axis)
            previous = None
            for k in LEVELS:
                labs = quantize(axis, k)
                if previous is not None:
                    np.testing.assert_array_equal(previous, (labs - 1) // 2 + 1)
                previous = labs
                record(
                    panel,
                    f"U{k:02d}",
                    rgb,
                    repair,
                    labs,
                    reconstruction(rgb, labs),
                    {"bins": k, "level": "nested", "median_filter": 0},
                )
            # Same ordinal denoising across all K. Median on the scalar before binning
            # removes isolated ordering changes without making the threshold sets non-nested.
            filtered = ndi.median_filter(axis, size=5)
            for k in LEVELS:
                labs = quantize(filtered, k)
                record(
                    panel,
                    f"M{k:02d}",
                    rgb,
                    repair,
                    labs,
                    reconstruction(rgb, labs),
                    {"bins": k, "level": "nested", "spatial_median": 5},
                )
        else:
            from adaptive import candidates

            axis = np.load(OUT / panel / "axis.npy")
            for name, (labs, recon, diagnostics) in candidates(rgb, axis, repair).items():
                record(panel, name, rgb, repair, labs, recon, diagnostics)
    export_table()


def export_table():
    rows = []
    for panel in PANELS:
        for file in sorted((OUT / panel).glob("*/metrics.json")):
            m = json.loads(file.read_text(encoding="utf8"))
            for zone, data in m["zones"].items():
                rows.append(
                    {
                        "panel": panel,
                        "method": m["method"],
                        "zone": zone,
                        "nonempty": m["actual_labels"],
                        "components": m["components"],
                        "tiny_lt16": m["tiny_components_lt16px"],
                        "mean_rgb": data["rgb"]["mean"],
                        "p90_rgb": data["rgb"]["p90"],
                        "mean_delta_e": data["delta_e"]["mean"],
                        "mean_overlay_l2": data["blend_rgb"]["mean"],
                        "edge_px": data["edges"],
                        "edge_per_1000": data["edges_per_1000px"],
                    }
                )
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
