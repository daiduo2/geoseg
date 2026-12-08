"""Decode the independently locked selections, draw the comparison, and verify the trial."""

import json
from html import escape

import numpy as np
from PIL import Image, ImageDraw

from prepare_transfer import ACTIONS, HERE, OUT, TRIAL, load_json, sha
from prepare_boards import edge_overlay
from render_focus import font


NAMES = {"keep": "原边", "despike": "去尖刺", "relocate": "边界重定位"}


def main():
    manifest = load_json(OUT / "manifest.json")
    metrics = load_json(OUT / "metrics.json")["cases"]
    assert sha(TRIAL / "operators.py") == manifest["frozen_operator_sha256"]
    keys = load_json(OUT / "key.json")
    records = {}
    for role, codes in keys.items():
        ballot = load_json(HERE / (role + ".json"))
        assert codes.keys() == ballot.keys()
        for stem, key in codes.items():
            assert sha(OUT / "packets" / role / (stem + ".png")) == key["sha256"]
            vote = ballot[stem]
            assert vote["choice"] in vote["equivalent"] and type(vote["handoff"]) is bool
            record = records.setdefault(key["case"], {"votes": {}})
            record["votes"][role] = {
                "action": key["slots"][vote["choice"]],
                "equivalent": [key["slots"][s] for s in vote["equivalent"]],
                "handoff": vote["handoff"],
                "reason": vote["reason"],
                "board": f"packets/{role}/{stem}.png",
                "ballot_sha256": sha(HERE / (role + ".json")),
            }
    canvas = Image.new("RGB", (1104, 536), "white")
    draw = ImageDraw.Draw(canvas)
    page = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ph01 独立图源检验</title>
<style>body{max-width:1150px;margin:auto;padding:24px;font:16px/1.6 system-ui;color:#17313a}img{max-width:100%}a{color:#0e6672}table{border-collapse:collapse}td,th{padding:6px 10px;border:1px solid #ccd9da}</style><h1>ph01 独立图源检验</h1>
<p>Gui 等论文 Fig. 8 的左下尖端取早先只读原图时锁定的 S1 窗口。另一窗口在右侧棕色／橄榄色接触处，只改 27 个标签像素，注入 9 px 折返。底图、参考标签和三种算子均沿用项目归档版本。两份盲图更换了方法排序和窗口编号。</p>
<img src="comparison.png" alt="降噪底图、修前边界与盲选结果">
<p><a href="metrics.json">全部候选、精确边与样条量测</a> · <a href="results.json">解码与选择记录</a> · <a href="manifest.json">来源及冻结的窗口</a> · <a href="../postselect_01/index.html">Fig. 5A 前一轮</a></p>"""
    ]
    for col, t in enumerate(("降噪底图", "修前精确边", "主盲选结果")):
        draw.text((18 + col * 360, 8), t, font=font(21), fill="#183842")
    for i, (case, title, view) in enumerate(
        [
            ("tip", "底图可见的左下尖端", (5, 284, 58, 311)),
            ("spike", "仅加入标签的伪刺", (151, 258, 204, 285)),
        ]
    ):
        record = records[case]
        current = manifest["sites"][case]
        data = OUT / "cases" / (case + ".npz")
        assert sha(data) == current["input_sha256"]
        with np.load(data) as ar:
            x, y = ar["origin"]
            x0, y0, x1, y1 = view
            roi = np.s_[y0 - y : y1 - y, x0 - x : x1 - x]
            src = ar["rgb"][roi]
            choices = record["votes"]
            selected = choices["primary"]["action"]
            imgs = [
                Image.fromarray(src).resize(
                    (src.shape[1] * 6, src.shape[0] * 6), Image.Resampling.NEAREST
                ),
                edge_overlay(src, ar["initial"][roi], 6),
                edge_overlay(src, ar[selected][roi], 6),
            ]
            target = ar["editable"] & ~ar["repair"]
            rowstats = {}
            for action in ACTIONS:
                cand = ar[action]
                ref = ar["reference"]
                np.testing.assert_array_equal(cand[~target], ar["initial"][~target])
                row = {"changed_vs_reference": int((cand != ref)[target].sum())}
                if case == "spike":
                    delta = []
                    for column in range(175, 180):

                        def contact(grid):
                            profile = grid[:, column - x]
                            hits = np.flatnonzero((profile[:-1] == 9) & (profile[1:] == 10)) + y + 1
                            hits = hits[(hits >= 252) & (hits < 284)]
                            assert len(hits) == 1
                            return int(hits[0])

                        delta.append(contact(cand) - contact(ref))
                    row.update(center_dy=delta[2], five_columns_dy=delta)
                else:
                    yy, xx = np.nonzero(cand[294 - y : 310 - y, 13 - x : 30 - x] == 10)
                    row.update(
                        bottom_y=int(yy.max() + 295),
                        bottom_columns=(xx[yy == yy.max()] + 13).tolist(),
                        thickness_below_y298_at_x18_5=int(
                            np.sum(cand[298 - y : 310 - y, 18 - x] == 10)
                        ),
                    )
                audit = metrics[case]["outcomes"][action]
                assert row["changed_vs_reference"] == audit["raw_reference_different_in_window"]
                if case == "spike":
                    np.testing.assert_array_equal(
                        row["five_columns_dy"], audit["exact"]["residual_y_px"]
                    )
                else:
                    assert (
                        row["thickness_below_y298_at_x18_5"]
                        == audit["tip"]["thickness_below_grid_y298_at_x18_5"]
                    )
                row["strict_v1"] = audit["strict_v1"]
                row["edge_error"] = audit["geometry"]["edge_error"]
                row["overlay_l2_mean"] = audit["target_overlay_l2"]["mean"]
                rowstats[action] = row
            record["exact"] = rowstats
            record["selections_pixel_identical"] = bool(
                np.array_equal(ar[selected], ar[choices["replicate"]["action"]])
            )
        if case == "spike":
            caps = [
                title,
                f"中央偏移 {rowstats['keep']['center_dy']:+d} px",
                f"{NAMES[selected]}　中央偏移 {rowstats[selected]['center_dy']:+d} px",
            ]
        else:
            caps = [
                title,
                f"尖部截面厚度 {rowstats['keep']['thickness_below_y298_at_x18_5']} px",
                f"{NAMES[selected]}　尖部截面厚度 {rowstats[selected]['thickness_below_y298_at_x18_5']} px",
            ]
        for col, (image, caption) in enumerate(zip(imgs, caps, strict=True)):
            pos = (18 + col * 360, 51 + i * 225)
            canvas.paste(image, pos)
            draw.text((pos[0], pos[1] + image.height + 5), caption, font=font(16), fill="#19333c")
        page.append(
            f"<h2>{title}</h2><table><tr><th>候选</th><th>与参考标签不同的像素</th><th>截面复核</th></tr>"
        )
        for act, row in rowstats.items():
            desc = (
                f"五列偏移 {row['five_columns_dy']} px"
                if case == "spike"
                else f"最下缘 y={row['bottom_y']}；末行占据列 {row['bottom_columns']}；x=18.5 的凸出厚度 {row['thickness_below_y298_at_x18_5']} px"
            )
            page.append(
                f"<tr><td>{NAMES[act]}</td><td>{row['changed_vs_reference']}</td><td>{desc}</td></tr>"
            )
        page.append("</table>")
        chosen = rowstats[selected]
        page.append(
            f"<p>主盲选整窗复核：分区中有 {chosen['changed_vs_reference']} 个标签像素不同于参考，"
            f"缺失与新增像素边合计 {chosen['edge_error']} 条。"
            f"冻结调色板下 50% 叠图的逐像素 RGB 距离均值为 {chosen['overlay_l2_mean']:.3f}。"
            f"上轮严格口径记录为 <code>{chosen['strict_v1']}</code>。</p>"
        )
        for role, name in (("primary", "主盲选"), ("replicate", "换序盲选")):
            vote = record["votes"][role]
            page.append(
                f'<p><a href="{vote["board"]}">{name}</a>选{NAMES[vote["action"]]}。{escape(vote["reason"])}</p>'
            )
    draw.text(
        (18, 503),
        "粉线为分区边界；同一窗口放大 6 倍。量测单位为原图像素。",
        font=font(15),
        fill="#435965",
    )
    canvas.save(OUT / "comparison.png")
    (OUT / "results.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf8"
    )
    (OUT / "index.html").write_text("\n".join(page) + "</html>", encoding="utf8")


if __name__ == "__main__":
    main()
