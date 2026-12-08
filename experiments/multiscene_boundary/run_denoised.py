"""Rebuild the eight boundary comparisons from a recorded clean raster per panel."""

import argparse
from hashlib import sha256
import json
import re
import sys

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2lab
from skimage.filters import sobel
from skimage.segmentation import watershed

from geoseg.core.image_ops import adaptive_blur, row_median_filter
from geoseg.modules.segment_engines.v4.postprocess import _nearest_median
from geoseg.preprocessing.absorption import absorb_artifacts, fill_mask_nearest_along_axis
from run_comparison import HERE, PANELS, ROOT, dump, run, sample_files

sys.path.insert(0, str(HERE.parent / "svg_vectorization"))
from run_baseline import CASES, COMMON
from run_vector_first import face_raster
import vtracer

CROPS = {
    "newimage_p0": (7, 8, 483, 183),
    "newimage_p1": (7, 9, 682, 183),
    "newimage_p2": (7, 6, 852, 181),
    "ph01_page8_panel3": (28, 0, 257, 332),
}
V6 = HERE.parent / "junction_lens_20261119_v2" / "delivery_v6_final"
SHARED = HERE.parent / "local_boundary_evidence" / "preprocessed_input"
PH_SAMPLES = [
    (35, 5),
    (35, 16),
    (35, 53),
    (35, 37),
    (35, 103),
    (35, 146),
    (35, 185),
    (35, 223),
    (35, 254),
    (35, 287),
    (35, 315),
]
# Paper23 boxes use the inspected 960-pixel-wide previews. Red fault traces,
# dashed barriers and their intersections are retained as structural evidence.
PAPER23_TEXT = {
    "paper23_fig7a": [
        (611, 68, 789, 89),
        (652, 90, 739, 109),
        (128, 249, 357, 272),
        (305, 153, 327, 174),
        (383, 150, 401, 170),
        (690, 148, 713, 170),
    ],
    "paper23_fault_guided": [
        (616, 69, 792, 90),
        (657, 90, 743, 110),
        (139, 248, 367, 271),
        (314, 153, 335, 174),
        (390, 150, 409, 170),
        (695, 148, 715, 169),
    ],
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def region(mask, box, value=True):
    x0, y0, x1, y1 = box
    mask[y0:y1, x0:x1] = value


def clean(panel, raw, crop):
    h, w = raw.shape[:2]
    mask = np.zeros((h, w), bool)
    legend = np.zeros_like(mask)
    if panel.startswith("newimage"):
        # Narrow dark marks on continuous colour fields include lettering,
        # overlapping crosses and ticks. The local median follows broad layers.
        gray = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY).astype(np.int16)
        background = cv2.medianBlur(gray.astype(np.uint8), 17).astype(np.int16)
        mask = (background - gray > 13) & (gray < 155)
        red = raw[..., 0].astype(np.int16) - raw[..., 2]
        local = cv2.medianBlur(raw, 17).astype(np.int16)
        mask |= red - (local[..., 0] - local[..., 2]) > 10
        if panel == "newimage_p0":
            mask[85:175, 125:235] |= raw[85:175, 125:235, 2] < 133
        mask = ndi.binary_dilation(mask, iterations=2)
    elif panel == "ph01_page8_panel3":
        region(mask, (28, 70, 54, 89))
    elif panel == "paper22_fig6":
        for box in [
            (32, 30, 115, 50),
            (34, 94, 114, 113),
            (290, 56, 346, 74),
            (298, 99, 355, 116),
            (187, 115, 214, 132),
            (216, 130, 287, 153),
        ]:
            region(mask, box)
        # Retain the data silhouette along the bottom of the eclogitization wedge.
        local = cv2.medianBlur(raw, 11).astype(np.int16)
        contrast = np.max(np.abs(raw.astype(np.int16) - local), axis=2)
        ink = (contrast > 21) | ((raw[..., 0].astype(int) - raw[..., 2]) > 30)
        mask &= ndi.binary_dilation(ink, iterations=1)
    elif panel in PAPER23_TEXT:
        for box in PAPER23_TEXT[panel]:
            region(mask, [round(v * w / 960) for v in box])
        lx, ly = (390, 243) if panel == "paper23_fig7a" else (397, 241)
        region(legend, (round(lx * w / 960), round(ly * w / 960), w, h))
    x0, y0, x1, y1 = crop
    rgb = raw[y0:y1, x0:x1]
    mask, legend = mask[y0:y1, x0:x1], legend[y0:y1, x0:x1]
    if panel == "ph01_page8_panel3":
        filled = fill_mask_nearest_along_axis(rgb, mask)
    else:
        filled = absorb_artifacts(rgb, mask, inpaint_radius=5)
    if legend.any():
        left = np.where(legend.any(0))[0][0]
        donor = np.median(filled[:, left - 16 : left - 6], axis=1).astype(np.uint8)
        filled[legend] = np.broadcast_to(donor[:, None], filled.shape)[legend]
    return adaptive_blur(row_median_filter(filled, size=5)), mask | legend, legend


def ph01_faces(rgb, crop, folder):
    rgba = Image.fromarray(rgb).convert("RGBA")
    config = {**COMMON, **CASES["raw_spline"], "color_precision": 8, "layer_difference": 6}
    svg = vtracer.Config(**config).convert_pixels(rgba.tobytes(), *rgba.size)
    (folder / "trace.svg").write_text(svg, encoding="utf-8")
    owners, fills = face_raster(svg)
    samples = [rgb[y - crop[1], x - crop[0]] for x, y in PH_SAMPLES]
    colors = np.array([list(bytes.fromhex(c[1:])) for c in fills], dtype=float)
    assigned = np.linalg.norm(colors[:, None] - np.asarray(samples), axis=2).argmin(1) + 1
    if (owners == 0).any():
        nearest = ndi.distance_transform_edt(
            owners == 0, return_distances=False, return_indices=True
        )
        owners = owners[tuple(nearest)]
    dump(
        folder / "face_assignment.json",
        {
            "sample_xy_original": PH_SAMPLES,
            "sample_rgb": np.asarray(samples).tolist(),
            "face_labels": assigned.tolist(),
        },
    )
    labels = ndi.median_filter(assigned[owners - 1], size=3)
    # Below original row 255 the reviewed crop contains rust, olive and
    # orange. JPEG mixtures on their contacts resemble two upper units.
    # Reassign only those impossible face IDs, retaining the actual SVG split.
    lower = labels[255 - crop[1] :]
    unsupported = ~np.isin(lower, [9, 10, 11])
    nearest_lower = ndi.distance_transform_edt(
        unsupported, return_distances=False, return_indices=True
    )
    lower[unsupported] = lower[tuple(nearest_lower)][unsupported]
    fragments = np.zeros_like(labels, dtype=bool)
    for value in np.unique(labels):
        cc, _ = ndi.label(labels == value)
        fragments |= (cc > 0) & (np.bincount(cc.ravel())[cc] < 20)
    nearest = ndi.distance_transform_edt(fragments, return_distances=False, return_indices=True)
    return labels[tuple(nearest)]


def refine_structural(cleaned, prior, legend):
    # Same-colour units can be separated only by structural interpretation.
    # Freeze reviewed unit interiors and regrow a 3 px boundary band on clean RGB.
    prior = fill_mask_nearest_along_axis(prior, legend)
    markers = np.zeros_like(prior, dtype=np.int32)
    for value in np.unique(prior):
        components, count = ndi.label(prior == value)
        for i, box in enumerate(ndi.find_objects(components), 1):
            component = components[box] == i
            distance = ndi.distance_transform_edt(np.pad(component, 1))[1:-1, 1:-1]
            core = distance > 3
            if not core.any():
                core = component & (distance == distance.max())
            markers[box][core] = int(value) + 1
    gradient = np.maximum.reduce([sobel(cleaned[:, :, ch].astype(float)) for ch in range(3)])
    return watershed(gradient, markers) - 1


def process(panel, out):
    folder = out / "inputs" / panel
    folder.mkdir(parents=True)
    source, historical = sample_files(panel)
    raw = np.array(Image.open(source).convert("RGB"))
    crop = CROPS.get(panel, (0, 0, raw.shape[1], raw.shape[0]))
    clean_path = folder / "denoised.png"
    labels_path = folder / "labels.npz"
    dependencies = [source]
    if panel == "paper22_fig5a":
        clean_path = SHARED / "shared_input.png"
        labels_path = V6 / "labels.npz"
        frozen = json.loads((V6.parent / "freeze_manifest.json").read_text())["copies"]
        expected = next(item["sha256"] for item in frozen if item["copy"] == "denoised.png")
        hashes = json.loads((V6 / "file_hashes.json").read_text())
        if digest(clean_path) != expected or any(
            digest(V6 / f) != hashes[f] for f in ("labels.npz", "curves.npz")
        ):
            raise ValueError("Fig.5A frozen v6 input or delivery differs")
        dependencies += [V6 / "curves.npz", SHARED / "report.json"]
        method = "reuse frozen denoised input and reviewed v6 geometry-derived labels"
    else:
        cleaned, mask, legend = clean(panel, raw, crop)
        Image.fromarray(cleaned).save(clean_path)
        Image.fromarray(mask).save(folder / "repair_mask.png")
        # Read the emitted PNG so the segmenter and reviewer use identical bytes.
        cleaned = np.array(Image.open(clean_path))
        if panel.startswith("newimage"):
            # Use iter5 only for the material colour prototypes. The grey
            # annotation class of P0/P1 has no geological interpretation.
            ids = [0, 1, 2] if panel == "newimage_p0" else [0, 1, 2, 3]
            x0, y0, x1, y1 = crop
            with np.load(historical) as data:
                prior = data["labels"][y0:y1, x0:x1]
            seeds = np.uint8([np.median(cleaned[(prior == i) & ~mask], axis=0) for i in ids])
            labels = _nearest_median(rgb2lab(cleaned), rgb2lab(seeds[None])[0], median_size=5)
            dump(folder / "palette.json", {"iter5_material_ids": ids, "rgb": seeds.tolist()})
            dependencies += [historical, folder / "palette.json"]
            method = "project v4 nearest-median on clean crop; iter5 material palette"
        elif panel == "ph01_page8_panel3":
            labels = ph01_faces(cleaned, crop, folder)
            method = "VTracer cutout on clean crop; audited material-colour exemplars"
            dependencies += [folder / "trace.svg", folder / "face_assignment.json"]
        else:
            with np.load(historical) as data:
                labels = refine_structural(cleaned, data["labels"], legend)
            method = "clean RGB watershed with historical structural cores; 3 px erosion"
            dependencies.append(historical)
        dependencies.append(folder / "repair_mask.png")
        np.savez_compressed(labels_path, labels=labels.astype(np.int32))
    deps = dependencies + [clean_path, labels_path]
    dump(
        folder / "lineage.json",
        {
            "panel": panel,
            "crop_xyxy": crop,
            "method": method,
            "denoised": clean_path.relative_to(ROOT).as_posix(),
            "labels": labels_path.relative_to(ROOT).as_posix(),
            "hashes": {p.relative_to(ROOT).as_posix(): digest(p) for p in deps},
        },
    )
    run(panel, out, labels_path, clean_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--panel", choices=PANELS)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        parser.error("invalid run ID")
    for panel in [args.panel] if args.panel else PANELS:
        process(panel, HERE / "runs" / args.run_id)


if __name__ == "__main__":
    main()
