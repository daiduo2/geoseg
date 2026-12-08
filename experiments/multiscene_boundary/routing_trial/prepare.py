"""Prepare paired local interventions on checksum-verified, previously denoised panels."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
OUT = BASE / "runs/routing_trial/v1"
PH = "ph01_page8_panel3"
FIG = "paper22_fig5a"

# Edit boxes use panel coordinates. Context is padded equally in all arms.
# Replay files are earlier outputs on the byte-identical denoised image.
SITES = [
    (
        "K7",
        PH,
        (160, 125, 221, 165),
        "miss",
        "injected",
        "collapse67",
        "Remove the right purple/grey contact locally on the validated SVG baseline.",
    ),
    (
        "A4",
        PH,
        (12, 151, 70, 181),
        "offset",
        "injected",
        "offset",
        "Displace the existing interface with a smooth 4 px normal-to-row shift.",
    ),
    (
        "M2",
        PH,
        (157, 193, 202, 235),
        "spike",
        "injected",
        "spike",
        "Insert a narrow upward/downward label excursion at the local contact.",
    ),
    (
        "T8",
        PH,
        (102, 147, 137, 178),
        "occlusion",
        "ambiguous",
        "none",
        "Previously reviewed H5. Vertical stroke interrupts the material contacts.",
    ),
    (
        "G3",
        PH,
        (138, 174, 202, 214),
        "miss",
        "replay",
        "ph01_v1",
        "First SVG run omits the lower brown/orange contact and doubles part of the upper edge; audited SVG uses the identical clean panel.",
    ),
    (
        "J5",
        FIG,
        (241, 115, 292, 142),
        "miss",
        "injected",
        "collapse85",
        "Remove a span of the grey lens from the v6 target.",
    ),
    (
        "C8",
        FIG,
        (83, 55, 149, 86),
        "offset",
        "injected",
        "offset",
        "Shift the label transition while keeping its two bounding materials.",
    ),
    (
        "R6",
        FIG,
        (72, 86, 124, 117),
        "spike",
        "injected",
        "spike",
        "Insert a narrow excursion at the two-material contact.",
    ),
    (
        "D2",
        FIG,
        (323, 110, 355, 134),
        "tip",
        "reference",
        "none",
        "Reviewed right lens tip, A3; preserve the v6 shape.",
    ),
    (
        "B9",
        FIG,
        (196, 110, 256, 136),
        "offset",
        "replay",
        "v5",
        "Archived v5 on the v6 denoised input, left end of the lens.",
    ),
    (
        "V1",
        "paper22_fig6",
        (97, 48, 155, 79),
        "offset",
        "injected",
        "offset",
        "Shift a black-stroke contact; adjacent materials are similar in colour.",
    ),
    (
        "F4",
        "newimage_p0",
        (139, 91, 196, 127),
        "occlusion",
        "ambiguous",
        "none",
        "C2: source observations replaced within the dense crosses.",
    ),
    (
        "H7",
        "paper23_fig7a",
        (386, 360, 454, 411),
        "occlusion",
        "ambiguous",
        "none",
        "J5: unsupported inferred connection across a gap in visible fault traces.",
    ),
]


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def edges(labels):
    mask = np.zeros(labels.shape, bool)
    mask[1:] |= labels[1:] != labels[:-1]
    mask[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    return mask


def overlay(im, mask, color):
    im = im.copy()
    im[mask] = np.array(color, dtype=np.uint8)
    return im


def packet(rgb, full, box, input_labels, target, editable, repair, with_reference):
    context = Image.fromarray(full)
    ImageDraw.Draw(context).rectangle(box, outline="magenta", width=max(1, full.shape[1] // 400))
    edge = edges(input_labels)
    active_box = Image.fromarray(rgb)
    y, x = np.where(editable)
    ImageDraw.Draw(active_box).rectangle(
        (int(x.min()), int(y.min()), int(x.max()), int(y.max())), outline="magenta"
    )
    tiles = [
        ("Panel / crop", context),
        ("Denoised / work box", active_box),
        ("Current edges", Image.fromarray(overlay(rgb, edge, [255, 0, 167]))),
        ("Repair pixels (orange)", Image.fromarray(overlay(rgb, repair, [250, 166, 25]))),
    ]
    if with_reference:
        if target is not None:
            tiles.append(
                (
                    "Reviewed reference edges",
                    Image.fromarray(overlay(rgb, edges(target), [48, 255, 55])),
                )
            )
        else:
            tiles.append(("No resolved reference", Image.fromarray(rgb)))
    board = Image.new("RGB", (len(tiles) * 226, 215), "#25282c")
    draw = ImageDraw.Draw(board)
    for i, (caption, image) in enumerate(tiles):
        scale = min(222 / image.width, 177 / image.height)
        image = image.resize(
            (max(1, round(scale * image.width)), max(1, round(scale * image.height))),
            Image.Resampling.NEAREST if scale >= 1 else Image.Resampling.LANCZOS,
        )
        board.paste(image, (i * 226, 23))
        draw.text((i * 226 + 2, 4), caption, fill="white")
    return board


def replay_file(panel, variant):
    if variant == "ph01_v1":
        return BASE / f"runs/denoised_01/inputs/{panel}"
    return ROOT / "experiments/junction_lens_20261119_v2/inputs"


def build():
    current = load_json(BASE / "current_cases.json")["cases"]
    cases = []
    for code, panel, box, kind, mode, variant, note in SITES:
        folder = BASE / "runs" / current[panel] / "inputs" / panel
        lineage = load_json(folder / "lineage.json")
        for key in ("denoised", "labels"):
            path = lineage[key]
            assert sha(ROOT / path) == lineage["hashes"][path], path
        clean = np.array(Image.open(ROOT / lineage["denoised"]).convert("RGB"))
        whole = np.load(ROOT / lineage["labels"])["labels"]
        mask_path = folder / "repair_mask.png"
        if panel == FIG:
            mask_path = (
                ROOT / "experiments/local_boundary_evidence/preprocessed_input/repair_mask.png"
            )
        else:
            assert sha(mask_path) == lineage["hashes"][mask_path.relative_to(ROOT).as_posix()]
        mask = np.array(Image.open(mask_path).convert("L")) > 0
        assert mask.shape == whole.shape == clean.shape[:2]
        x0, y0, x1, y1 = box
        h, w = whole.shape
        left, top, right, bottom = (
            max(0, x0 - 16),
            max(0, y0 - 16),
            min(w, x1 + 16),
            min(h, y1 + 16),
        )
        crop = np.s_[top:bottom, left:right]
        rgb = clean[crop]
        ref = whole[crop].copy()
        initial = ref.copy()
        yy, xx = np.mgrid[top:bottom, left:right]
        edit = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
        repair = mask[crop]
        mid = (x0 + x1) // 2
        provenance = {}
        if variant.startswith("collapse"):
            src, dst = (7, 6) if variant == "collapse67" else (8, 5)
            initial[edit & (ref == src)] = dst
        elif variant in ("offset", "spike"):
            if variant == "spike":
                shift = np.maximum(0, 9 - 3 * np.abs(xx - mid))
            else:
                shift = np.rint(4 * np.maximum(0, 1 - ((xx - mid) / ((x1 - x0) / 2)) ** 2)).astype(
                    int
                )
            initial[edit] = whole[np.clip(yy - shift, 0, h - 1), xx][edit]
        elif mode == "replay":
            archive = replay_file(panel, variant)
            f = archive / ("labels.npz" if variant == "ph01_v1" else "v5_labels.npz")
            assert sha(archive / "denoised.png") == lineage["hashes"][lineage["denoised"]]
            initial = np.load(f)["labels"][crop].copy()
            provenance = {"prior": f.relative_to(ROOT).as_posix(), "prior_sha256": sha(f)}
        changed = int(((ref != initial) & edit).sum())
        if mode in ("injected", "replay"):
            assert changed > 0, (code, changed)
        case_out = OUT / "cases" / code
        case_out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            case_out / "input.npz",
            rgb=rgb,
            labels=initial,
            reference=ref,
            editable=edit,
            repair=repair,
        )
        for role in ("agent", "reviewer"):
            dest = OUT / "packets" / role
            dest.mkdir(parents=True, exist_ok=True)
            packet(
                rgb,
                clean,
                (left, top, right - 1, bottom - 1),
                initial,
                None if mode == "ambiguous" else ref,
                edit,
                repair,
                role == "reviewer",
            ).save(dest / f"{code}.png")
        cases.append(
            dict(
                id=code,
                panel=panel,
                fold="dev" if panel == PH else "holdout",
                kind=kind,
                mode=mode,
                bbox=list(box),
                context_bbox=[left, top, right, bottom],
                note=note,
                lineage=(folder / "lineage.json").relative_to(ROOT).as_posix(),
                denoised_sha256=sha(ROOT / lineage["denoised"]),
                ref_sha256=sha(ROOT / lineage["labels"]),
                mask_sha256=sha(mask_path),
                altered_reference_pixels=changed,
                **provenance,
            )
        )
    (OUT / "manifest.json").write_text(
        json.dumps(
            {
                "cases": cases,
                "protocol": "Whole-source holdout. ph01 development; other source figures held out. No parameter selection on held-out data. Fixed action relocate. Editable boxes supplied to all arms. Reviewer has reference when available; independent selector sees current inputs only.",
            },
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    build()
