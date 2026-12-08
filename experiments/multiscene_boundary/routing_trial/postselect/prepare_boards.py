"""Replay the frozen three actions and build anonymously ordered, source-only visual packets."""

import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
TRIAL = HERE.parent
sys.path.insert(0, str(TRIAL))
from operators import apply  # noqa: E402
from prepare import ROOT, load_json, sha  # noqa: E402

PREVIOUS = TRIAL.parent / "runs/routing_trial/v1"
OUT = PREVIOUS.parent / "postselect_01"
ACTIONS = ("keep", "despike", "relocate")


def edge_overlay(rgb, labels, scale):
    # Draw on true pixel sides, after upsampling, leaving both adjacent colors visible.
    h, w = labels.shape
    im = Image.fromarray(rgb).resize((w * scale, h * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(im)
    for y, x in zip(*np.nonzero(labels[:, 1:] != labels[:, :-1])):
        x, y = (int(x) + 1) * scale, int(y) * scale
        draw.line((x, y, x, y + scale), fill="#fe159b", width=2)
    for y, x in zip(*np.nonzero(labels[1:] != labels[:-1])):
        x, y = int(x) * scale, (int(y) + 1) * scale
        draw.line((x, y, x + scale, y), fill="#fe159b", width=2)
    return im


def make_board(rgb, panel, box, edit, repair, grids, mapping):
    h, w = rgb.shape[:2]
    scale = min(7, 356 // max(h, w))
    tw, th = w * scale, h * scale
    context = panel.copy()
    left, top, right, bottom = box
    ImageDraw.Draw(context).rectangle(
        (left, top, right - 1, bottom - 1), outline="#ff179c", width=max(1, context.width // 400)
    )
    context.thumbnail((tw, th), Image.Resampling.LANCZOS)
    source = Image.fromarray(rgb).resize((tw, th), Image.Resampling.NEAREST)
    masked = rgb.copy()
    masked[repair] = ((masked[repair].astype(float) + [255, 155, 5]) / 2).astype(np.uint8)
    focus = Image.fromarray(masked).resize((tw, th), Image.Resampling.NEAREST)
    y, x = np.where(edit)
    ImageDraw.Draw(focus).rectangle(
        (
            int(x.min()) * scale,
            int(y.min()) * scale,
            (int(x.max()) + 1) * scale - 1,
            (int(y.max()) + 1) * scale - 1,
        ),
        outline="cyan",
        width=2,
    )
    tiles = [
        ("Context", context),
        ("Denoised source", source),
        ("Work box / repair (orange)", focus),
    ]
    tiles.extend(
        (slot, edge_overlay(rgb, grids[action], scale)) for slot, action in mapping.items()
    )
    gap, head = 8, 22
    board = Image.new("RGB", (3 * (tw + gap) + gap, 2 * (th + gap + head) + gap), "#f5f4ef")
    draw = ImageDraw.Draw(board)
    for i, (caption, im) in enumerate(tiles):
        x, y = gap + i % 3 * (tw + gap), gap + i // 3 * (th + gap + head)
        draw.text((x, y), caption, fill="#1a2630")
        board.paste(im, (x, y + head))
    return board


def main():
    manifest = load_json(PREVIOUS / "manifest.json")
    data = load_json(PREVIOUS / "evaluation.json")
    assert data["manifest_sha256"] == sha(PREVIOUS / "manifest.json")
    assert data["operator_sha256"] == sha(TRIAL / "operators.py")
    measured = load_json(PREVIOUS / "geometry/measurements.json")
    keys = {"primary": {}, "replicate": {}}
    evidence = {}
    for case in manifest["cases"]:
        cid = case["id"]
        input_path = PREVIOUS / "cases" / cid / "input.npz"
        assert sha(input_path) == data["cases"][cid]["input_sha256"]
        with np.load(input_path, allow_pickle=False) as a:
            rgb, initial, editable, repair = [a[k] for k in ("rgb", "labels", "editable", "repair")]
        lineage = load_json(ROOT / case["lineage"])
        clean_path = ROOT / lineage["denoised"]
        assert sha(clean_path) == case["denoised_sha256"]
        panel = Image.open(clean_path).convert("RGB")
        box = case["context_bbox"]
        np.testing.assert_array_equal(rgb, np.asarray(panel.crop(tuple(box))))
        grids = {}
        candidate_hashes = {}
        for action in ACTIONS:
            pred = apply(action, rgb.copy(), initial.copy(), editable.copy(), repair.copy())
            prior = PREVIOUS / "candidates" / cid / f"{action}.npz"
            with np.load(prior, allow_pickle=False) as old:
                np.testing.assert_array_equal(pred, old["labels"])
            frozen = ~editable | repair
            np.testing.assert_array_equal(pred[frozen], initial[frozen])
            if cid in measured["cases"]:
                assert sha(prior) == measured["cases"][cid]["candidate_file_sha256"][action]
            grids[action] = pred
            candidate_hashes[action] = sha(prior)
        evidence[cid] = {
            "input_sha256": sha(input_path),
            "denoised_sha256": sha(clean_path),
            "saved_candidate_file_sha256": candidate_hashes,
            "paired_identical": [
                [a, b]
                for i, a in enumerate(ACTIONS)
                for b in ACTIONS[i + 1 :]
                if np.array_equal(grids[a], grids[b])
            ],
        }
        order = list(ACTIONS)
        random.Random("postselect-v1-" + cid).shuffle(order)
        for role in keys:
            if role == "replicate":
                # A cyclic permutation moves every algorithm to a different display column.
                shift = random.Random("repeat-v1-" + cid).choice((1, 2))
                order = order[shift:] + order[:shift]
            mapping = dict(zip("ABC", order, strict=True))
            stem = hashlib.sha256(f"packet-v1/{role}/{cid}".encode()).hexdigest()[:10]
            folder = OUT / "packets" / role
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{stem}.png"
            make_board(rgb, panel, box, editable, repair, grids, mapping).save(path)
            keys[role][stem] = {"case": cid, "slots": mapping, "board_sha256": sha(path)}
    (OUT / "key.json").write_text(json.dumps(keys, indent=2), encoding="utf8")
    (OUT / "replay.json").write_text(
        json.dumps(
            {
                "operator_sha256": data["operator_sha256"],
                "manifest_sha256": data["manifest_sha256"],
                "cases": evidence,
            },
            indent=2,
        ),
        encoding="utf8",
    )
    print(
        f"{len(evidence) * len(ACTIONS)} grids matched the previous run; {2 * len(evidence)} blinded boards"
    )


if __name__ == "__main__":
    main()
