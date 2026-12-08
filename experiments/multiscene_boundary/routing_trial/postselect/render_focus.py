"""Render the two locked Fig. 5A comparisons at the same magnification."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import numpy as np

from prepare_boards import HERE, OUT, PREVIOUS, edge_overlay, load_json


def font(size):
    for path in (Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/simhei.ttf")):
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.truetype("DejaVuSans.ttf", size)


def main():
    old = load_json(PREVIOUS / "evaluation.json")["cases"]
    geom = load_json(PREVIOUS / "geometry/measurements.json")["cases"]
    key = load_json(OUT / "key.json")["primary"]
    choices = load_json(HERE / "primary.json")
    scale = 6
    labels = {"keep": "原边", "relocate": "边界重定位", "despike": "去尖刺"}
    board = Image.new("RGB", (1024, 534), "white")
    draw = ImageDraw.Draw(board)
    for col, name in enumerate(("降噪底图", "修前选法的结果", "修后盲选的结果")):
        draw.text((16 + col * 336, 8), name, font=font(20), fill="#162c39")
    for i, (cid, title, zoom) in enumerate(
        (
            ("R6", "Fig. 5A · 人工加入的尖刺", (73, 88, 125, 114)),
            ("D2", "Fig. 5A · 参考图上的薄尖", (312, 105, 364, 131)),
        )
    ):
        row = old[cid]
        stem, packet = next((s, k) for s, k in key.items() if k["case"] == cid)
        choice = choices[stem]
        assert not choice["handoff"]
        actions = [row["groups"]["agent"]["action"], packet["slots"][choice["choice"]]]
        with np.load(PREVIOUS / "cases" / cid / "input.npz") as inp:
            rgb = inp["rgb"]
        x0, y0, _, _ = row["case"]["context_bbox"]
        left, top, right, bottom = zoom
        crop = np.s_[top - y0 : bottom - y0, left - x0 : right - x0]
        base = rgb[crop]
        tiles = [
            Image.fromarray(base).resize(
                ((right - left) * scale, (bottom - top) * scale), Image.Resampling.NEAREST
            )
        ]
        captions = [title]
        for action in actions:
            with np.load(PREVIOUS / "candidates" / cid / (action + ".npz")) as ar:
                tiles.append(edge_overlay(base, ar["labels"][crop], scale))
            measure = geom[cid]["results"][action]["panel"]["exact"]
            if cid == "R6":
                caption = f"中央截线偏移 {measure['residual_px']:+.0f} px"
            else:
                caption = f"尖端 x = {measure['tip_x']:.0f} px"
            captions.append(f"{labels[action]}　{caption}")
        y = 52 + i * 228
        for col, (im, caption) in enumerate(zip(tiles, captions, strict=True)):
            x = 16 + col * 336
            board.paste(im, (x, y))
            draw.text((x, y + im.height + 6), caption, font=font(16), fill="#173541")
    draw.text(
        (16, 505),
        "粉线为精确分区边界。两个窗口均放大 6 倍；数值单位为底图像素。",
        font=font(15),
        fill="#435965",
    )
    board.save(OUT / "focus.png")


if __name__ == "__main__":
    main()
