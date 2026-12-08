"""Render coded scene and preregistered window panels with a shared residual scale."""

import argparse
import json

from PIL import Image, ImageDraw, ImageFont

from run_lab import OUT, PANELS, HERE, dump

# Codes fixed in advance, independent of residuals and image quality.
UNIFORM = {"A": "U32", "B": "U04", "C": "U64", "D": "U16", "E": "U08"}
FONT = ImageFont.load_default(size=16)


def sheet(panel, codes, name, windows):
    case = OUT / panel
    rows = [("source", None), *codes.items()]
    base = Image.open(case / "input.png").convert("RGB")
    tiles = [("reconstruction", None), ("edges", None)]
    tiles += [("edges", window["bbox"]) for window in windows.values()]
    widths = [365, 365, 162, 162, 162]
    height = 100
    board = Image.new("RGB", (sum(widths) + 58, (height + 5) * len(rows) + 29), "#202428")
    draw = ImageDraw.Draw(board)
    headings = ["Solid partition", "Contours", "Transition", "Smooth area", "Repair area"]
    x = 55
    for title, width in zip(headings, widths):
        draw.text((x, 4), title, fill="white", font=FONT)
        x += width
    for r, (code, method) in enumerate(rows):
        y = 27 + r * (height + 5)
        draw.text((1, y + 9), code, fill="white", font=FONT)
        x = 55
        for (file, box), w in zip(tiles, widths):
            im = (
                base.copy()
                if method is None
                else Image.open(case / method / (file + ".png")).convert("RGB")
            )
            if box:
                im = im.crop(box)
            s = min(w / im.width, height / im.height)
            im = im.resize(
                (round(im.width * s), round(im.height * s)),
                Image.Resampling.NEAREST if s > 1 else Image.Resampling.LANCZOS,
            )
            board.paste(im, (x, y))
            x += w
    board.save(OUT / (panel + "_" + name + ".png"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    config = json.loads((HERE / "reviewer.json").read_text(encoding="utf8"))
    sets = {"uniform": UNIFORM}
    if args.adaptive:
        sets["optimized"] = {
            "F": "M16",
            "G": "U16",
            "H": "M32",
            "X1": "adaptive16",
            "X2": "freeze4_16_64",
        }
    for panel in PANELS:
        windows = next(v["windows"] for v in config["scenes"].values() if v["directory"] == panel)
        for name, codes in sets.items():
            sheet(panel, codes, name, windows)
    dump(OUT / "display_key.json", sets)


if __name__ == "__main__":
    main()
