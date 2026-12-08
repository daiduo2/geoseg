"""Aggregate available per-panel metrics and marks for an experiment manifest."""

from collections import Counter
import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_review_inputs(panel, lineage, decisions):
    expected = {k: lineage["hashes"][lineage[k]] for k in ("labels", "denoised")}
    if decisions["inputs"][panel] != expected:
        raise ValueError(f"Review coordinates and segment IDs require a new visual audit: {panel}")


def render_reviews(manifest, decisions):
    import numpy as np
    from run_comparison import dump, mark_panel, vertical_sections

    for panel, run_id in manifest["cases"].items():
        out = HERE / "runs" / run_id
        lineage = read_json(out / "inputs" / panel / "lineage.json")
        check_review_inputs(panel, lineage, decisions)
        sections = decisions["thin_sections"].get(panel)
        mark_panel(panel, out, decisions["panels"][panel], sections)
        if panel == "paper22_fig5a":
            (curve_file,) = [ROOT / f for f in lineage["hashes"] if f.endswith("/curves.npz")]
            with np.load(curve_file) as curves:
                paths = [curves[str(i)] + 0.5 for i in sections["segments"]]
            file = out / panel / "review_metrics.json"
            review = read_json(file)
            review["thin_layer"]["delivered_v6"] = vertical_sections(paths, sections["x_positions"])
            dump(file, review)


def overview(manifest, panels, path):
    from PIL import Image, ImageDraw, ImageFont
    from run_comparison import sample_files

    cell = 465
    font = ImageFont.load_default(size=17)
    tiles = []
    for panel in panels:
        out = HERE / "runs" / manifest["cases"][panel]
        lineage = read_json(out / "inputs" / panel / "lineage.json")
        raw_file, _ = sample_files(panel)
        raw = Image.open(raw_file).convert("RGB").crop(lineage["crop_xyxy"])
        clean = Image.open(ROOT / lineage["denoised"]).convert("RGB")
        with Image.open(out / panel / "comparison.png") as board:
            # The existing comparison renderer uses four tiles with headers.
            w = (board.width - 22) // 2
            h = round(clean.height * w / clean.width)
            left, top = w + 17, h + 85
            overlay = board.crop((left, top, left + w, top + h))
        scale = min((cell - 4) / clean.width, 260 / clean.height)
        size = (round(clean.width * scale), round(clean.height * scale))
        row = Image.new("RGB", (3 * cell, size[1] + 30), "#171c20")
        pen = ImageDraw.Draw(row)
        for j, (im, label) in enumerate(
            zip(
                [raw, clean, overlay],
                [f"{panel}  |  source crop", "Denoised input", "Exact + smoothed"],
            )
        ):
            pen.text((j * cell + 3, 3), label, font=font, fill="white")
            row.paste(im.resize(size, Image.Resampling.LANCZOS), (j * cell, 26))
        tiles.append(row)
    board = Image.new("RGB", (3 * cell, sum(row.height for row in tiles)))
    y = 0
    for row in tiles:
        board.paste(row, (0, y))
        y += row.height
    board.save(path)


def summarize(manifest):
    from run_comparison import PANELS

    if manifest["suite"] != "denoised_8" or set(manifest["cases"]) != set(PANELS):
        raise ValueError("The current suite requires all eight denoised cases")
    decisions = read_json(HERE / "denoised_review_points.json")
    panels = []
    shared_config = None
    interface_statuses = Counter()
    marked_actions = Counter()
    for panel, run_id in manifest["cases"].items():
        folder = HERE / "runs" / run_id / panel
        metrics = read_json(folder / "metrics.json")
        review = read_json(folder / "review_metrics.json")
        lineage_path = folder.parent / "inputs" / panel / "lineage.json"
        lineage = read_json(lineage_path)
        check_review_inputs(panel, lineage, decisions)
        recorded = [
            {k: v for k, v in row.items() if k != "spot_distances"} for row in review["marks"]
        ]
        if recorded != decisions["panels"][panel]:
            raise ValueError(f"Review differs from the current marked decisions: {panel}")
        clean, labels = lineage["denoised"], lineage["labels"]
        if (
            lineage["panel"] != panel
            or not clean.endswith(".png")
            or metrics["inputs"] != {p: lineage["hashes"][p] for p in (clean, labels)}
        ):
            raise ValueError(f"Compared inputs do not match the clean segmentation for {panel}")
        if metrics["panel"] != panel:
            raise ValueError(f"Wrong panel in {folder}")
        if shared_config is None:
            shared_config = metrics["config"]
        elif shared_config != metrics["config"]:
            raise ValueError(f"Smoothing config differs for {panel}")
        for path, expected in lineage["hashes"].items():
            if sha256((ROOT / path).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Input changed since the run: {path}")
        statuses = Counter(
            row["status"] for row in metrics["segments"] if row["kind"] == "interface"
        )
        interface_statuses.update(statuses)
        actions = Counter(mark["action"] for mark in review["marks"])
        marked_actions.update(actions)
        panels.append(
            {
                "panel": panel,
                "run_id": run_id,
                "directory": folder.relative_to(HERE).as_posix(),
                "inputs": metrics["inputs"],
                "lineage": lineage_path.relative_to(HERE).as_posix(),
                "segmentation": lineage["method"],
                "crop_xyxy": lineage["crop_xyxy"],
                "interfaces": sum(statuses.values()),
                "fit": statuses["ok"],
                "fallback": sum(statuses.values()) - statuses["ok"],
                "junctions": len(metrics["junctions"]),
                "departed_junctions": [
                    j for j in metrics["junctions"] if j["max_departure_px"] > 0
                ],
                "validator_errors": metrics["current_validator"],
                "marked_actions": actions,
            }
        )
    return {
        "suite": manifest["suite"],
        "smoothing_config": shared_config,
        "totals": {
            "panels": len(panels),
            "interfaces": sum(interface_statuses.values()),
            "interface_statuses": interface_statuses,
            "junctions": sum(panel["junctions"] for panel in panels),
            "departed_junctions": sum(len(panel["departed_junctions"]) for panel in panels),
            "panels_with_validator_errors": [p["panel"] for p in panels if p["validator_errors"]],
            "marked_actions": marked_actions,
        },
        "panels": panels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--render", action="store_true", help="Replay reviewed marks and overview images"
    )
    args = parser.parse_args()
    manifest = read_json(HERE / "current_cases.json")
    if args.render:
        render_reviews(manifest, read_json(HERE / "denoised_review_points.json"))
    report = summarize(manifest)
    if args.render:
        overview(
            manifest,
            ["newimage_p0", "newimage_p1", "newimage_p2", "paper22_fig5a"],
            HERE / "runs" / "current_color_panels.png",
        )
        overview(
            manifest,
            ["ph01_page8_panel3", "paper22_fig6", "paper23_fault_guided", "paper23_fig7a"],
            HERE / "runs" / "current_structure_panels.png",
        )
    path = HERE / "runs" / "current_summary.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path)
    print(json.dumps(report["totals"], ensure_ascii=False))


if __name__ == "__main__":
    main()
