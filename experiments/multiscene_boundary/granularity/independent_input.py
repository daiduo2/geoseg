"""Prepare Uge et al. Fig. 6b from the local publication for the rounds workbench."""

import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from color_axis import coordinates
from geoseg.core.image_ops import adaptive_blur, row_median_filter
from geoseg.preprocessing.absorption import absorb_artifacts
from run_lab import LEVELS, OUT, digest, dump, quantize, reconstruction, record


def prepare(pdf):
    if digest(pdf) != "2c2ec48e0db921a44be1a4355f991051fcde6236fc0d32bda689d0804eb0edb7":
        raise ValueError("Figure coordinates refer to the reviewed PDF edition")
    src = OUT.parent / "independent_01/source"
    src.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pdfimages", "-f", "9", "-l", "9", "-j", str(pdf), str(src / "fig6")], check=True)
    jpg = src / "fig6-000.jpg"
    fig = Image.open(jpg).convert("RGB")
    fig.crop((0,608,1756,1186)).resize((878,289), Image.Resampling.LANCZOS).save(src / "panel_with_scale.png")
    bounds = [148, 704, 1568, 1166]
    raw = np.asarray(fig.crop(bounds).resize((710, 231), Image.Resampling.LANCZOS))
    Image.fromarray(raw).save(src / "raw.png")
    # Rotate the low-velocity end to the left. Include only the bar's interior.
    strip = np.rot90(np.asarray(fig)[699:1167, 1626:1658], k=-1)
    strip_path = src / "vp_strip.png"
    Image.fromarray(strip).save(strip_path)
    ticks = [1126, 1040, 955, 869, 784, 698]
    manifest = src / "source.json"
    dump(manifest, dict(paper=pdf.name, doi="10.1029/2025JB032388", page=9, figure="6b",
         pdf_sha256=digest(pdf), source_file_sha256=digest(jpg), panel_xyxy=bounds,
         bar_xyxy=[1626, 699, 1658, 1167], strip_file=strip_path.name,
         strip_file_sha256=digest(strip_path), calibration=dict(quantity="Vp", units="km/s",
         ticks_source_y=ticks, ticks_strip_x=[1166-y for y in ticks], tick_values=[2,3,4,5,6,7])))

    # Use the existing continuous-section denoising chain. Restrict the dark-ink
    # selector to printed numerals, the panel letter, and the OBS marker row.
    gray = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY).astype(np.int16)
    local = cv2.medianBlur(gray.astype(np.uint8), 17).astype(np.int16)
    mask = np.zeros(gray.shape, bool)
    ink = (local-gray>13) & (raw.max(axis=2)<130)
    for x,y,r,b in [(0,82,18,100),(6,53,24,75),(35,45,48,70),(248,80,290,108),
                     (292,71,316,89),(293,95,318,114),(320,58,333,76),
                     (392,48,420,68),(276,149,293,167),(684,195,710,223)]:
        mask[y:b,x:r] = ink[y:b,x:r]
    yy = np.arange(231)[:, None]
    yellow = (raw[...,0]>140) & (raw[...,1]>130) & (raw[...,2]<120) & (yy>29) & (yy<44)
    mask = ndi.binary_dilation(mask | yellow, iterations=2)
    clean = adaptive_blur(row_median_filter(absorb_artifacts(raw, mask, inpaint_radius=5), size=5))
    case = OUT / "uge6b"
    case.mkdir(parents=True, exist_ok=True)
    Image.fromarray(clean).save(case / "input.png")
    Image.fromarray(mask).save(case / "repair_mask.png")
    axes, meta = coordinates({"uge6b":clean}, {"uge6b":mask}, manifest)
    dump(case / "source.json", dict(clean_sha=digest(case/"input.png"), repair_sha=digest(case/"repair_mask.png"),
                                   source="../../independent_01/source/source.json", color_axis=meta))
    scalar = ndi.median_filter(axes["uge6b"], size=5)
    for k in LEVELS:
        labels = quantize(scalar,k)
        record("uge6b", f"M{k:02}", clean, mask, labels, reconstruction(clean, labels), "Source Vp bar; spatial median 5")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    prepare(parser.parse_args().pdf)
