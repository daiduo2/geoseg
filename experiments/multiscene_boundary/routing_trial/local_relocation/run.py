"""Compare the archived whole-window solve to a constrained solve on four fixed windows."""

import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from local_band import locate

HERE = Path(__file__).resolve().parent
TRIAL = HERE.parent
sys.path.insert(0, str(TRIAL / "postselect"))
from prepare_boards import ROOT, apply, load_json, make_board, sha  # noqa: E402

RUNS = TRIAL.parent / "runs/routing_trial"
OUT = RUNS / "local_relocation_01"


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def inputs(case):
    source, kind = case.split("_")
    if source == "fig":
        d = RUNS / "v1"
        cid = {"tip": "D2", "spike": "R6"}[kind]
        record = load_json(d / "evaluation.json")["cases"][cid]
        meta = record["case"]
        path = d / "cases" / cid / "input.npz"
        assert sha(path) == record["input_sha256"]
        with np.load(path) as ar:
            rgb, labels, reference, edit, repair = [
                ar[k] for k in ("rgb", "labels", "reference", "editable", "repair")
            ]
        prior = d / "candidates" / cid / "relocate.npz"
        geometry = load_json(d / "geometry/measurements.json")
        assert sha(prior) == geometry["cases"][cid]["candidate_file_sha256"]["relocate"]
        with np.load(prior) as ar:
            whole = ar["labels"]
        lineage_path = meta["lineage"]
        box = meta["context_bbox"]
    else:
        d = RUNS / "transfer_ph01_01"
        manifest = load_json(d / "manifest.json")
        meta = manifest["sites"][kind]
        path = d / "cases" / (kind + ".npz")
        assert sha(path) == meta["input_sha256"]
        with np.load(path) as ar:
            rgb, labels, reference, edit, repair, whole = [
                ar[k] for k in ("rgb", "initial", "reference", "editable", "repair", "relocate")
            ]
        lineage_path = manifest["lineage"]
        box = meta["context_xyxy"]
    lineage = load_json(ROOT / lineage_path)
    clean_path = ROOT / lineage["denoised"]
    assert sha(clean_path) == lineage["hashes"][lineage["denoised"]]
    panel = Image.open(clean_path).convert("RGB")
    np.testing.assert_array_equal(rgb, np.asarray(panel.crop(tuple(box))))
    return rgb, labels, reference, edit, repair, whole, panel, box, path


def main():
    (OUT / "cases").mkdir(parents=True, exist_ok=True)
    key = {"primary": {}, "repeat": {}}
    manifest = {
        "algorithm_sha256": sha(HERE / "local_band.py"),
        "frozen_operator_sha256": sha(TRIAL / "operators.py"),
        "cases": {},
    }
    assert (
        manifest["frozen_operator_sha256"]
        == load_json(RUNS / "postselect_01/replay.json")["operator_sha256"]
    )
    for cid in ("fig_tip", "fig_spike", "ph_tip", "ph_spike"):
        rgb, init, ref, edit, repair, archived, panel, box, path = inputs(cid)
        whole = apply("relocate", rgb.copy(), init.copy(), edit.copy(), repair.copy())
        np.testing.assert_array_equal(whole, archived)
        mask, proposals = locate(rgb, init, edit, repair)
        local = apply("relocate", rgb.copy(), init.copy(), mask.copy(), repair.copy())
        np.testing.assert_array_equal(local[~mask], init[~mask])
        grids = {"keep": init, "whole": whole, "local": local}
        dest = OUT / "cases" / (cid + ".npz")
        np.savez_compressed(
            dest,
            rgb=rgb,
            initial=init,
            reference=ref,
            editable=edit,
            repair=repair,
            local_mask=mask,
            origin=box[:2],
            **grids,
        )
        manifest["cases"][cid] = {
            "source_npz": path.relative_to(ROOT).as_posix(),
            "source_sha256": sha(path),
            "npz_sha256": sha(dest),
            "box": box,
            "mask_pixels": int(mask.sum()),
            "proposals_in_crop": proposals,
        }
        order = list(grids)
        random.Random("local-band-01/" + cid).shuffle(order)
        for role in key:
            if role == "repeat":
                order = order[1:] + order[:1]
            stem = hashlib.sha256(f"band-01/{cid}/{role}".encode()).hexdigest()[:10]
            slots = dict(zip("ABC", order, strict=True))
            folder = OUT / "packets" / role
            folder.mkdir(parents=True, exist_ok=True)
            png = folder / (stem + ".png")
            make_board(rgb, panel, box, edit, repair, grids, slots).save(png)
            key[role][stem] = {"case": cid, "slots": slots, "hash": sha(png)}
    save(OUT / "manifest.json", manifest)
    save(OUT / "key.json", key)


if __name__ == "__main__":
    main()
