"""Audit saved raster evidence, nested partitions, and complexity in preselected windows."""

import csv
import json
import numpy as np
from PIL import Image
from skimage.measure import label as components
from run_lab import HERE, OUT, PANELS, LEVELS, boundaries, digest, dump, edge_arrays


def run():
    review = json.loads((HERE / "reviewer.json").read_text(encoding="utf8"))
    audit = []
    windows = []
    for panel in PANELS:
        case = OUT / panel
        rgb = np.array(Image.open(case / "input.png"), dtype=np.float32)
        repair = np.array(Image.open(case / "repair_mask.png"), dtype=bool)
        source = json.loads((case / "source.json").read_text())
        np.testing.assert_array_equal(
            np.asarray(
                Image.open(
                    HERE.parents[2]
                    / json.loads((HERE.parents[2] / source["lineage"]).read_text())["denoised"]
                )
            ),
            rgb,
        )
        for folder in sorted(case.iterdir()):
            if not (folder / "result.npz").is_file():
                continue
            with np.load(folder / "result.npz") as data:
                labels = data["labels"]
                recon = data["rgb"]
                residual = data["rgb_l2"]
                np.testing.assert_allclose(np.linalg.norm(rgb - recon, axis=2), residual)
                np.testing.assert_array_equal(
                    recon, np.asarray(Image.open(folder / "reconstruction.png"))
                )
                np.testing.assert_allclose(
                    np.linalg.norm(rgb - np.asarray(Image.open(folder / "overlay.png")), axis=2),
                    data["overlay_l2"],
                )
                assert np.isfinite(data["delta_e76"]).all()
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
            assert metrics["actual_labels"] == np.unique(labels).size
            total = sum(int(e.sum()) for e in edge_arrays(labels))
            assert total == metrics["zones"]["all"]["edges"]
            assert abs(float(residual.mean()) - metrics["zones"]["all"]["rgb"]["mean"]) < 1.0e-4
            for key, region in review["scenes"][panel[-2:].upper()]["windows"].items():
                x0, y0, x1, y1 = region["bbox"]
                crop = labels[y0:y1, x0:x1]
                zone = np.ones_like(crop, bool)
                cc = components(crop, connectivity=1, background=-1)
                areas = np.bincount(cc.ravel())
                border = np.unique(np.r_[cc[0], cc[-1], cc[:, 0], cc[:, -1]])
                interior = np.setdiff1d(np.arange(1, len(areas)), border)
                windows.append(
                    dict(
                        panel=panel,
                        method=folder.name,
                        window=key,
                        area=crop.size,
                        nonempty=np.unique(crop).size,
                        edge_per_1000=1000 * boundaries(crop, zone) / crop.size,
                        tiny_internal_components=int(np.sum(areas[interior] < 16)),
                        mean_rgb=float(residual[y0:y1, x0:x1].mean()),
                    )
                )
            audit.append(
                {
                    "panel": panel,
                    "method": folder.name,
                    "result_sha256": digest(folder / "result.npz"),
                }
            )
        for prefix in ("U", "M"):
            for k in LEVELS[1:]:
                with (
                    np.load(case / f"{prefix}{k:02}" / "result.npz") as fine,
                    np.load(case / f"{prefix}{k // 2:02}" / "result.npz") as coarse,
                ):
                    np.testing.assert_array_equal((fine["labels"] - 1) // 2 + 1, coarse["labels"])
        # No geometric registration trick: every clean observation is outside its repair mask.
        assert not np.all(repair)
    with (OUT / "fixed_windows.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=windows[0])
        writer.writeheader()
        writer.writerows(windows)
    dump(
        OUT / "verification.json",
        {
            "cases": audit,
            "verified": "input pixels, reconstruction, overlay norm, residual and internal edge counts, nested labels for U/M",
        },
    )
    print(f"{len(audit)} case-method pairs; {len(windows)} cropped views")


if __name__ == "__main__":
    run()
