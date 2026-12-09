"""Bundle the three calibrated sections and their review sessions as one offline page."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from run_lab import LEVELS, OUT, digest

HERE = Path(__file__).resolve().parent
RUN = OUT.parent / "p1_rounds_01"


def encode(values):
    return base64.b64encode(np.ascontiguousarray(values).tobytes()).decode("ascii")


def panel_data(key):
    folder = OUT / key
    source = json.loads((folder / "source.json").read_text(encoding="utf8"))
    assert digest(folder / "input.png") == source["clean_sha"]
    assert digest(folder / "repair_mask.png") == source["repair_sha"]
    rgb = np.asarray(Image.open(folder / "input.png").convert("RGB"))
    repair = np.asarray(Image.open(folder / "repair_mask.png")) > 0
    with np.load(folder / "M64/result.npz") as result:
        finest = (result["labels"] - 1).astype(np.uint8)
    palette = np.zeros((128, 3), np.uint8)
    for level in LEVELS:
        codes = level + finest // (64 // level)
        with np.load(folder / f"M{level:02}/result.npz") as result:
            np.testing.assert_array_equal(codes - level + 1, result["labels"])
            for code in np.unique(codes):
                palette[code] = result["rgb"][codes == code][0]
            np.testing.assert_array_equal(palette[codes], result["rgb"])
    data = dict(
        panel=key,
        width=rgb.shape[1],
        height=rgb.shape[0],
        rgb=encode(rgb),
        finest=encode(finest),
        palette=encode(palette),
        observed=encode((~ndi.binary_dilation(repair, iterations=3)).astype(np.uint8)),
    )
    data["id"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return data


def build(output, sessions):
    panels = {key: panel_data("newimage_" + key) for key in ("p0", "p1", "p2")}
    if (OUT / "uge6b" / "source.json").is_file():
        panels["uge6b"] = panel_data("uge6b")
    demos = {}
    for session in sessions:
        demo = json.loads(session.read_text(encoding="utf8"))
        key = demo["panel"].removeprefix("newimage_")
        if key not in panels or demo["dataset"] != panels[key]["id"] or key in demos:
            raise ValueError(f"Duplicate or incompatible session: {session}")
        demos[key] = demo
    page = (HERE / "rounds.html").read_text(encoding="utf8")
    source = OUT.parent / "independent_01/source/panel_with_scale.png"
    page = page.replace("/*UGE_SOURCE*/", base64.b64encode(source.read_bytes()).decode("ascii") if "uge6b" in panels else "")
    page = page.replace("/*PANELS*/", json.dumps(panels)).replace(
        "/*SESSIONS*/", json.dumps(demos, ensure_ascii=True)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUN / "index.html")
    parser.add_argument("--session", type=Path, action="append", default=[])
    args = parser.parse_args()
    build(args.out, args.session)
