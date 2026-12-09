"""Project RGB sections from Zhao et al. Fig. 7 onto their shared Vs colourbar."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import median_filter
from scipy.spatial.distance import cdist
from skimage.color import rgb2lab


def coordinates(
    images: dict[str, np.ndarray], masks: dict[str, np.ndarray], source_path: Path | None = None
) -> tuple[dict[str, np.ndarray], dict]:
    """Return float32 HxW maps for same-figure RGB images (uint8 or float [0,1]).

    Nonzero repair-mask pixels still receive a coordinate. The bar is fixed,
    independent of all input panels. Residual summaries exclude repaired pixels.
    """
    if images.keys() != masks.keys():
        raise ValueError("Supply one repair mask for each image with the same key")
    source_path = source_path or Path(__file__).with_name("newimage_fig7_source.json")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    strip = source_path.with_name(source["strip_file"])
    if sha256(strip.read_bytes()).hexdigest() != source["strip_file_sha256"]:
        raise ValueError(f"Colourbar SHA-256 mismatch: {strip}")
    with Image.open(strip) as im:
        colors = np.median(np.asarray(im.convert("RGB")), axis=0)
    # Suppress JPEG ringing at the frame and across single columns. Keep the
    # original spatial coordinate, even where several columns have one colour.
    colors[:6] = colors[6]
    colors[-6:] = colors[-7]
    colors = median_filter(colors, size=(9, 1), mode="nearest")
    bar_lab = rgb2lab(colors / 255.0)
    t = np.linspace(0.0, 1.0, len(colors))
    calibration = source["calibration"].copy()
    if "ticks_strip_x" in calibration:
        ticks, x0 = calibration["ticks_strip_x"], 0
    else:
        ticks, x0 = calibration["ticks_full_image_x"], source["crop_xyxy_half_open"][0]
    slope, intercept = np.polyfit(ticks, calibration["tick_values"], 1)
    quantity = calibration.get("quantity", "vs").lower()
    calibration[f"{quantity}_km_s_at_t_0_and_1"] = (slope * np.array([x0, x0 + len(t) - 1]) + intercept).tolist()
    metadata = {
        "mode": "source_colorbar",
        "source_manifest": source_path.name,
        "source_sha256": source["source_file_sha256"],
        "strip_sha256": source["strip_file_sha256"],
        "calibration": calibration,
        "projection": "Nearest CIE76 on vertically median RGB, edge-clamped 6 px, horizontal median 9 px. Median column of exact closest ties.",
        "ambiguity": "Span in normalized positions within 1 delta-E76 of the best match. Diagnostic colour tolerance, not a velocity confidence interval.",
        "panels": {},
    }
    axes = {}
    for key, image in images.items():
        rgb = np.asarray(image)
        mask = np.asarray(masks[key]) != 0
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != mask.shape or not rgb.size:
            raise ValueError(f"{key}: expected nonempty HxWx3 RGB and matching HxW repair mask")
        if rgb.dtype != np.uint8:
            if not np.issubdtype(rgb.dtype, np.floating) or not np.all((rgb >= 0) & (rgb <= 1)):
                raise ValueError(f"{key}: expected uint8 RGB or float RGB in [0, 1]")
        unique, inverse = np.unique(rgb.reshape(-1, 3), axis=0, return_inverse=True)
        lab = rgb2lab(unique.reshape(-1, 1, 3)).reshape(-1, 3)
        positions = np.empty(len(lab), np.float32)
        residual = np.empty(len(lab))
        ambiguity = np.empty(len(lab))
        for start in range(0, len(lab), 512):
            rows = slice(start, start + 512)
            distance = cdist(lab[rows], bar_lab)
            minimum = distance.min(axis=1, keepdims=True)
            tied = distance == minimum
            positions[rows] = np.nanmedian(np.where(tied, t, np.nan), axis=1)
            residual[rows] = minimum[:, 0]
            near = distance <= minimum + 1.0
            ambiguity[rows] = t[-1 - np.argmax(near[:, ::-1], axis=1)] - t[np.argmax(near, axis=1)]
        inverse = inverse.reshape(mask.shape)
        axes[key] = positions[inverse]
        valid = inverse[~mask]
        metadata["panels"][key] = {
            "unrepaired_pixels": int(valid.size),
            "repaired_pixels": int(mask.sum()),
            "unrepaired_delta_e76_p50_p95": np.percentile(residual[valid], [50, 95]).tolist() if valid.size else None,
            "unrepaired_ambiguity_span_p50_p95": np.percentile(ambiguity[valid], [50, 95]).tolist() if valid.size else None,
        }
    return axes, metadata
