"""Decode the two independent ballots and render the same four exact-boundary crops."""

import json
from html import escape

import numpy as np
from PIL import Image, ImageDraw

from run import HERE, OUT, load_json, sha
from prepare_boards import edge_overlay
from render_focus import font

VIEWS = {
    "fig_spike": ("Fig. 5A　伪刺", (72, 91, 124, 119)),
    "ph_spike": ("ph01　伪刺", (151, 257, 203, 285)),
    "fig_tip": ("Fig. 5A　透镜薄尖", (313, 106, 365, 134)),
    "ph_tip": ("ph01　左下真尖", (4, 283, 56, 311)),
}
NAMES = {"keep": "原边", "whole": "整窗重定位", "local": "局部重定位"}


def main():
    manifest = load_json(OUT / "manifest.json")
    metrics = load_json(OUT / "metrics.json")
    assert metrics["manifest_sha256"] == sha(OUT / "manifest.json")
    assert sha(HERE / "local_band.py") == manifest["algorithm_sha256"]
    key = load_json(OUT / "key.json")
    results = {cid: {} for cid in VIEWS}
    for role, mapping in key.items():
        ballot = load_json(HERE / (role + ".json"))
        assert ballot.keys() == mapping.keys()
        for stem, entry in mapping.items():
            b = ballot[stem]
            assert b["choice"] in b["equivalent"] and isinstance(b["handoff"], bool)
            file = f"packets/{role}/{stem}.png"
            assert sha(OUT / file) == entry["hash"]
            results[entry["case"]][role] = {
                "choice": entry["slots"][b["choice"]],
                "equivalent": [entry["slots"][c] for c in b["equivalent"]],
                "reason": b["reason"],
                "handoff": b["handoff"],
                "file": file,
            }
    canvas = Image.new("RGB", (1084, 760), "white")
    draw = ImageDraw.Draw(canvas)
    for j, title in enumerate(("降噪图与局部可动范围", "原边", "整窗重定位", "局部重定位")):
        draw.text((12 + j * 268, 5), title, font=font(18), fill="#243942")
    html = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>两图局部重定位</title>
<style>body{max-width:1140px;margin:24px auto;padding:0 18px;font:16px/1.55 system-ui;color:#19343d}img{max-width:100%}td,th{padding:6px 10px;border:1px solid #c8d7d8}table{border-collapse:collapse}a{color:#126570}</style><h1>ph01 与 Fig. 5A 局部重定位</h1>
<p>原边、上轮整窗重定位和本轮局部重定位共用降噪图与初始标签。首列青色仅标出本轮允许改变的像素。粉线是精确标签边。盲选时不显示局部可动区，不给参考边或误差。</p>
<img src="comparison.png" alt="四个窗口的三候选对照"><p><a href="metrics.json">参考、邻边与整窗误差</a> · <a href="manifest.json">冻结区和输入来源</a> · <a href="votes.json">逐窗盲选</a></p>"""
    ]
    for i, (cid, (title, box)) in enumerate(VIEWS.items()):
        meta = manifest["cases"][cid]
        path = OUT / "cases" / (cid + ".npz")
        assert sha(path) == meta["npz_sha256"]
        with np.load(path) as d:
            x, y = d["origin"]
            left, top, right, bottom = box
            roi = np.s_[top - y : bottom - y, left - x : right - x]
            rgb = d["rgb"][roi]
            loc = d["local_mask"][roi]
            maskview = rgb.copy()
            maskview[loc] = (0.65 * rgb[loc] + 0.35 * np.array([0, 244, 235])).astype(np.uint8)
            tiles = [Image.fromarray(maskview).resize((260, 140), Image.Resampling.NEAREST)]
            for action in NAMES:
                tiles.append(edge_overlay(rgb, d[action][roi], 5))
            for j, tile in enumerate(tiles):
                canvas.paste(tile, (12 + j * 268, 60 + i * 174))
            draw.text((12, 34 + i * 174), title, font=font(17), fill="#243942")
            detail = []
            spike = cid.endswith("spike")
            label = ("中心偏移（向下为正）" if spike else
                     "薄层最右端" if cid == "fig_tip" else "最下缘及其占据列")
            for action in NAMES:
                changed = d[action] != d["initial"]
                row = metrics["cases"][cid]["outcomes"][action]
                landmark = row["landmark"]
                if spike:
                    flanks = [row["edges"][s + "_flank"] for s in ("left", "right")]
                    left, right = [sum(d["altered"] for d in flank.values()) for flank in flanks]
                    desc = f"左 {left}、右 {right} 条像素边"
                    position = f'{landmark["center_residual_px"]:+d} px'
                elif cid == "fig_tip":
                    desc = f'x=345.5 处厚 {landmark["width_at_345.5"]} px'
                    position = f'x={landmark["tip_x"]}'
                else:
                    cols = landmark["terminal_columns"]
                    desc = f'x=18.5 处厚 {landmark["thickness_below_grid_y298_at_x18_5"]} px'
                    position = f'y={landmark["deepest_face_y"]}，x={min(cols)}…{max(cols)}'
                detail.append(
                    f"<tr><td>{NAMES[action]}</td><td>{position}</td><td>{desc}</td><td>{int(changed.sum())}</td></tr>"
                )
            column = "两侧邻边改动" if spike else "固定截线厚度"
            html.append(
                f"<h2>{title}</h2><p>局部可动区 {meta['mask_pixels']} 像素。</p><table><tr><th>候选</th><th>{label}</th><th>{column}</th><th>整窗改动标签像素</th></tr>{''.join(detail)}</table>"
            )
            for role, caption in (("primary", "主盲选"), ("repeat", "换序盲选")):
                v = results[cid][role]
                eq = "、".join(NAMES[a] for a in v["equivalent"])
                html.append(
                    f'<p><a href="{v["file"]}">{caption}</a>选{NAMES[v["choice"]]}。可接受的等价候选：{eq}。'
                    f"{'请求人工复核。' if v['handoff'] else ''}{escape(v['reason'])}</p>"
                )
    html.append("<p>伪刺是已知的五列注入误差。邻边按五列之外、两个相邻像素都位于同一侧的单位网格边计数，包含新增和移除。中心偏移相对注入前参考边。两个真尖都没有触发局部移动。四窗均来自已有实验，此轮只检验收窄可动范围的效果。</p>")
    draw.text(
        (12, 735),
        "青色为可动区；真尖没有触发局部移动。每个窗口放大 5 倍。",
        font=font(15),
        fill="#436067",
    )
    canvas.save(OUT / "comparison.png")
    (OUT / "votes.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf8"
    )
    (OUT / "index.html").write_text("\n".join(html) + "</html>", encoding="utf8")


if __name__ == "__main__":
    main()
