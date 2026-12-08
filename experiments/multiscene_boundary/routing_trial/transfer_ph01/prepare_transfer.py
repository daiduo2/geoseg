"""Locked independent-source pair on the project's ph01 denoised/label baseline."""

import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
TRIAL = HERE.parent
sys.path.insert(0, str(TRIAL / "postselect"))
from prepare_boards import ACTIONS, ROOT, apply, load_json, make_board, sha  # noqa: E402

BASE = TRIAL.parent
OUT = BASE / "runs/routing_trial/transfer_ph01_01"
PANEL = "ph01_page8_panel3"
BOXES = {"tip": (7, 288, 52, 310), "spike": (156, 252, 199, 284)}
CENTER = 177


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")


def main():
    previous = load_json(BASE / "runs/routing_trial/postselect_01/replay.json")
    assert sha(TRIAL / "operators.py") == previous["operator_sha256"]
    run = load_json(BASE / "current_cases.json")["cases"][PANEL]
    folder = BASE / "runs" / run / "inputs" / PANEL
    line = load_json(folder / "lineage.json")
    clean = ROOT / line["denoised"]
    label_path = ROOT / line["labels"]
    mask_path = folder / "repair_mask.png"
    for path in (clean, label_path, mask_path):
        assert sha(path) == line["hashes"][path.relative_to(ROOT).as_posix()]
    panel = Image.open(clean).convert("RGB")
    rgb = np.asarray(panel)
    repair = np.asarray(Image.open(mask_path).convert("L")) != 0
    with np.load(label_path) as ar:
        original = ar["labels"]
    assert original.shape == rgb.shape[:2] == repair.shape
    # One perturbed full panel; the positive control for preservation stays intact.
    initial = original.copy()
    x0, y0, x1, y1 = BOXES["spike"]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    shift = np.maximum(0, 9 - 3 * np.abs(xx - CENTER))
    initial[y0:y1, x0:x1] = original[yy - shift, xx]
    changed = initial != original
    assert changed.sum() == 27 and not np.any(changed & repair)
    assert set(original[changed]) == {10} and set(initial[changed]) == {9}
    proof = (
        ROOT
        / "experiments/anchor_confidence_20261119_sop/singularity_benchmark_02/source_audit/source_features_frozen.json"
    )
    historic = load_json(proof)
    target = next(f for f in historic["features"] if f["id"] == "S1")
    assert sha(ROOT / "validation/curated/images/ph01_page8_panel3.jpg") == historic["sha256"]
    crop_offset = np.asarray(line["crop_xyxy"][:2])
    assert tuple(np.array(target["roi_xyxy"]) - np.tile(crop_offset, 2)) == BOXES["tip"]
    pdf = ROOT / "tests/fixtures/ph01/gxae11701.pdf"
    fig5 = (
        ROOT
        / "experiments/anchor_confidence_20261119_sop/exploration_07/text_evidence/text_priors.json"
    )
    manifest = {
        "panel": PANEL,
        "source": "Gui et al., JGE, Fig. 8, PDF p. 8",
        "doi": "10.1093/jge/gxae117",
        "other_doi": load_json(fig5)["source_doi"],
        "pdf_sha256": sha(pdf),
        "lineage": str((folder / "lineage.json").relative_to(ROOT).as_posix()),
        "denoised_sha256": sha(clean),
        "reference_sha256": sha(label_path),
        "repair_sha256": sha(mask_path),
        "frozen_operator_sha256": previous["operator_sha256"],
        "tip_prior": str(proof.relative_to(ROOT).as_posix()),
        "sites": {},
        "spike_perturbation": {
            "center_x": CENTER,
            "five_column_shift": [3, 6, 9, 6, 3],
            "changed_pixels": 27,
        },
        "assessment": "Spike: same interface, center and all five columns relative to unaltered clean labels. Tip: S1 source-visible leftward protrusion; deepest connected olive front in columns 13..29, thickness below y=298 at x=18.5; keep original strict whole-window criteria separately.",
    }
    assert manifest["doi"] != manifest["other_doi"]
    (OUT / "cases").mkdir(parents=True, exist_ok=True)
    keys = {"primary": {}, "replicate": {}}
    for name, box in BOXES.items():
        x0, y0, x1, y1 = box
        left, top = max(0, x0 - 16), max(0, y0 - 16)
        right, bottom = min(panel.width, x1 + 16), min(panel.height, y1 + 16)
        crop = np.s_[top:bottom, left:right]
        before = initial[crop]
        edit = np.zeros(before.shape, bool)
        edit[y0 - top : y1 - top, x0 - left : x1 - left] = True
        assert not repair[crop][edit].any()
        grids = {}
        for action in ACTIONS:
            candidate = apply(
                action, rgb[crop].copy(), before.copy(), edit.copy(), repair[crop].copy()
            )
            np.testing.assert_array_equal(
                candidate[~edit | repair[crop]], before[~edit | repair[crop]]
            )
            grids[action] = candidate
        assert np.array_equal(grids["keep"], before)
        dataset = OUT / "cases" / (name + ".npz")
        np.savez_compressed(
            dataset,
            rgb=rgb[crop],
            initial=before,
            reference=original[crop],
            editable=edit,
            repair=repair[crop],
            origin=[left, top],
            **grids,
        )
        manifest["sites"][name] = {
            "editable_xyxy": box,
            "context_xyxy": [left, top, right, bottom],
            "input_sha256": sha(dataset),
        }
        order = list(ACTIONS)
        random.Random("transfer-ph01-01/" + name).shuffle(order)
        for role in keys:
            if role == "replicate":
                order = order[1:] + order[:1]
            slots = dict(zip("ABC", order, strict=True))
            stem = hashlib.sha256(f"transfer01/{role}/{name}".encode()).hexdigest()[:10]
            dest = OUT / "packets" / role
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / (stem + ".png")
            make_board(
                rgb[crop], panel, (left, top, right, bottom), edit, repair[crop], grids, slots
            ).save(path)
            keys[role][stem] = {"case": name, "slots": slots, "sha256": sha(path)}
    save_json(OUT / "manifest.json", manifest)
    save_json(OUT / "key.json", keys)


if __name__ == "__main__":
    main()
