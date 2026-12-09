"""Independently replay the accepted two-round transfer trials and render comparisons."""

import base64
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from skimage.measure import label

from build_rounds import RUN, panel_data
from continuous_review import heat
from run_lab import OUT, dump, edge_arrays, edge_image


def block_means(array, size):
    h, w = np.array(array.shape[:2]) // size
    return array[: h * size, : w * size].reshape(h, size, w, size, 3).mean(axis=(1, 3))


def main(session):
    record = json.loads(session.read_text(encoding="utf8"))
    landmarks = {
        "newimage_p0": ([30, 35, 170, 82], [240, 1, 460, 36]),
        "newimage_p1": ([110, 78, 225, 111], [279, 123, 365, 160]),
        "newimage_p2": ([150, 75, 221, 147], [300, 97, 420, 149]),
        "uge6b": ([445, 68, 710, 123], [0, 0, 710, 38]),
    }
    first_box, second_box = landmarks[record["panel"]]
    folder = OUT / record["panel"]
    data = panel_data(record["panel"])
    assert data["id"] == record["dataset"] and data["palette"] == record["palette"]
    with np.load(folder / "M64/result.npz") as archive:
        finest_labels = archive["labels"]
    rgb = np.array(Image.open(folder / "input.png").convert("RGB"))
    observed = ~ndi.binary_dilation(
        np.array(Image.open(folder / "repair_mask.png")) > 0, iterations=3
    )
    palette = np.frombuffer(base64.b64decode(record["palette"]), np.uint8).reshape(-1, 3)
    with np.load(folder / "M16/result.npz") as f:
        initial = (15 + f["labels"]).astype(np.uint8)
        np.testing.assert_array_equal(palette[initial], f["rgb"])
    codes = [initial]
    levels = [np.full(initial.shape, 16, int)]
    boxes = [None]
    for n, step in enumerate(record["rounds"]):
        target = step["level"]
        x, y, r, b = step["box"]
        roi = np.zeros(initial.shape, bool)
        roi[y:b, x:r] = True
        previous = codes[-1]
        expected = previous.copy()
        with np.load(folder / f"M{target:02}/result.npz") as target_data:
            target_ids = target_data["labels"] + target - 1
        for old in np.unique(levels[-1]):
            if old == target:
                continue
            with np.load(folder / f"M{min(target, old):02}/result.npz") as ancestor:
                components = label(ancestor["labels"], connectivity=1, background=-1)
            movable = (levels[-1] == old) & ~np.isin(components, np.unique(components[~roi]))
            expected[movable] = target_ids[movable]
        actual = np.frombuffer(base64.b64decode(step["codes"]), np.uint8).reshape(initial.shape)
        assert n == step["parent"]
        np.testing.assert_array_equal(expected, actual)
        np.testing.assert_array_equal(previous[~roi], actual[~roi])
        codes.append(actual)
        boxes.append(roi)
        levels.append(2 ** np.floor(np.log2(actual.astype(float))).astype(int))

    # Stable landmarks in native denoised-panel coordinates, half-open.
    def window(box):
        x, y, r, b = box
        return np.s_[y:b, x:r]

    first = window(first_box)
    second = window(second_box)
    rows, visual = [], []
    for i, (ids, level, roi) in enumerate(zip(codes, levels, boxes)):
        solid = palette[ids]
        parent16 = (ids.astype(int) - level) * 16 // level + 16
        # This run mixes only 16/32. Every 16-level colour interval must survive.
        np.testing.assert_array_equal(parent16, initial)
        for edge, upper in zip(edge_arrays(ids), edge_arrays(finest_labels)):
            assert not (edge & ~upper).any(), "Unexpected seam outside the calibrated contours"
        err = np.linalg.norm(solid.astype(float) - rgb, axis=2)
        parts = label(ids, connectivity=1, background=-1)
        areas = np.bincount(parts.ravel())[1:]
        prev = codes[max(0, i - 1)]
        differences = np.any(solid != palette[prev], axis=2)
        outside_edges = int((edge_image(ids) != edge_image(prev))[~roi].sum()) if i else 0
        if record["panel"] == "uge6b":
            assert outside_edges == 0
        edges = rgb.copy()
        edges[edge_image(ids)] = [45, 34, 58]
        scale_err = block_means(solid, 4) - block_means(rgb, 4)
        rows.append(
            dict(
                round=i,
                components=len(areas),
                tiny=int((areas < 16).sum()),
                changed_rgb=int(differences.sum()),
                changed_codes=int((ids != prev).sum()),
                outside_rgb=int(differences[~roi].sum()) if i else 0,
                outside_labels=int((ids != prev)[~roi].sum()) if i else 0,
                outside_edges=outside_edges,
                observed_rgb=float(err[observed].mean()),
                block4_whole_rgb=float(np.linalg.norm(scale_err, axis=2).mean()),
                first_changed=int((ids[first] != prev[first]).sum()),
                first_rgb=float(err[first][observed[first]].mean()),
                second_components_visible=int(len(np.unique(parts[second]))),
                second_changed=int((ids[second] != prev[second]).sum()),
            )
        )
        visual.append([Image.fromarray(a) for a in (solid, edges, heat(err))])
    assert rows[1]["first_changed"] > 0
    if record["panel"] != "uge6b":
        assert rows[2]["first_changed"] == 0
        np.testing.assert_array_equal(edge_image(codes[1])[first], edge_image(codes[2])[first])
        np.testing.assert_array_equal(palette[codes[1]][first], palette[codes[2]][first])
    controls = {
        "newimage_p0": {"tongue_tip": [244, 61, 276, 83], "lower_arch": [275, 116, 450, 174]},
        "newimage_p1": {"right_band": [510, 70, 625, 123]},
        "newimage_p2": {"right_lobe": [526, 57, 630, 105], "warm_cap": [675, 0, 840, 29]},
        "uge6b": {"western_trough": [0,70,228,155], "deep_red": [0,154,710,231], "obs_row": [0,29,710,45]},
    }[record["panel"]]
    for bounds in controls.values():
        control = window(bounds)
        for current in codes[1:]:
            np.testing.assert_array_equal(current[control], initial[control])
            np.testing.assert_array_equal(
                edge_image(current)[control], edge_image(initial)[control]
            )
    dump(
        session.parent / "checks.json",
        dict(
            first_xyxy=first_box,
            second_xyxy=second_box,
            unchanged_controls_xyxy=controls,
            rows=rows,
        ),
    )
    font = ImageFont.truetype("msyh.ttc", 18)
    if record["panel"] == "uge6b":
        sheet = Image.new("RGB", (1450, 845), "white")
        pen = ImageDraw.Draw(sheet)
        for col, name in enumerate(["16 档基线", "右侧过渡带局部 32 档"]):
            pen.text((10 + col*722, 3), name, font=font, fill="#173e48")
            for row, title in enumerate(["纯色重建", "实际标签边界", "残差 · RGB 距离 0–48"]):
                y = 33 + row*269
                pen.text((10 + col*722,y), title, font=font, fill="#173e48")
                sheet.paste(visual[col][row], (10 + col*722, y+29))
        sheet.save(session.parent / "comparison.png")
        np.savez_compressed(session.parent / "accepted.npz", baseline=initial, round1=codes[1], palette=palette)
        print(json.dumps(rows))
        return
    sheet = Image.new("RGB", (1375, 468), "white")
    pen = ImageDraw.Draw(sheet)
    for col, title in enumerate(["纯色重建", "实际标签边界", "残差 · 固定 RGB 距离 0–48"]):
        pen.text((104 + col * 423, 6), title, font=font, fill="#173e48")
    for row, views in enumerate(visual):
        pen.text(
            (8, 74 + row * 140), ["16 档基线", "第一轮", "第二轮"][row], font=font, fill="#234751"
        )
        for col, img in enumerate(views):
            img.thumbnail((416, 115), Image.Resampling.LANCZOS)
            sheet.paste(img, (104 + col * 423, 44 + row * 140))
    sheet.save(session.parent / "comparison.png")
    np.savez_compressed(
        session.parent / "accepted.npz",
        baseline=initial,
        round1=codes[1],
        round2=codes[2],
        palette=palette,
    )
    print(json.dumps(rows))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, nargs="?", default=RUN / "session2.json")
    main(parser.parse_args().session)
