"""Write the local review index from the measured outputs and source images."""

import json
from html import escape

from run_lab import OUT, PANELS


def table(headers, rows):
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{escape(str(c))}</th>" for c in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>" for row in rows
        )
        + "</tbody></table>"
    )


def img(path, caption):
    return f'<figure><a href="{path}"><img src="{path}" alt="{escape(caption)}" loading="lazy"></a><figcaption>{escape(caption)}</figcaption></figure>'


def main():
    page = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><title>分区粒度对照</title>
<style>body{max-width:1150px;margin:auto;padding:30px 20px;font:16px/1.55 system-ui;color:#17232e}h1,h2{border-bottom:1px solid #ccd6df}
table{border-collapse:collapse;margin:10px 0}td,th{text-align:right;border:1px solid #d1dbe2;padding:4px 9px;font-variant-numeric:tabular-nums}
th{background:#edf2f5}figure{margin:6px 0}img{max-width:100%}summary{cursor:pointer;color:#17608a}.row{display:grid;grid-template-columns:1fr 1fr;gap:8px}
figcaption{font-size:.9rem}a{color:#075d96}</style><h1>分区粒度实验</h1>
<p>三张剖面来自同一幅发表图，沿用八图实验的实际降噪输入。先看 8–16 档能否保住可辨色带，再对窄层局部比较 32 档。已知真实界面的合成对照单列于末尾。</p>
<p>均匀分档图中 B、E、D、A、C 依次是 4、8、16、32、64 档。优化对照图中 F 为中值滤波后 16 档，G 为直接 16 档，H 为中值滤波后 32 档，X1 从 16 档起步局部调整，X2 从 4 档起步逐轮冻结。<a href="curve_audit/summary.csv">两个固定窗口的曲线审计</a> · <a href="../../../granularity/reviewer.json">盲审窗口与判据</a></p>
<p><a href="metrics.csv">逐图指标</a> · <a href="fixed_windows.csv">九窗统计</a> · <a href="display_key.json">图中编号对照</a> · <a href="axis.json">色标来源</a> · <a href="verification.json">复验记录</a></p>
<p>实色分区按对应分区的代表色重建。RGB 残差取降噪图和实色重建图逐像素的欧氏距离。半透明叠图另行计算。红黄色热图的统一上限为 48 RGB 单位。界面长度按相邻像素之间的水平、垂直异色边计数。</p>"""
    ]
    for p in PANELS:
        page.append(f"<h2>{p}</h2>")
        page.append(img(p + "_uniform.png", "统一档位与固定审阅窗口"))
        page.append(img(p + "_optimized.png", "空间中值与局部冻结"))
        methods = [f for f in (OUT / p).iterdir() if (f / "metrics.json").is_file()]
        rows = []
        details = []
        for f in sorted(methods):
            m = json.loads((f / "metrics.json").read_text(encoding="utf8"))
            z = m["zones"]["all"]
            rows.append(
                [
                    f.name,
                    m["actual_labels"],
                    m["components"],
                    m["tiny_components_lt16px"],
                    round(z["rgb"]["mean"], 2),
                    round(z["rgb"]["p90"], 2),
                    round(z["delta_e"]["mean"], 2),
                    z["edges"],
                ]
            )
            details.append(
                "<details><summary>" + f.name + " · 分区、叠图与残差</summary><div class=row>"
            )
            for file, title in [
                ("reconstruction", "实色重建"),
                ("edges", "降噪图与界面"),
                ("overlay", "半透明叠图"),
                ("residual", "RGB 残差"),
            ]:
                details.append(img(f"{p}/{f.name}/{file}.png", title))
            details.append("</div>")
            diag = m["algorithm"]
            if "rounds" in diag:
                details.append(
                    table(
                        ["轮次", "冻结率", "此次改变像素", "已冻结像素被改写", "平均 RGB 残差"],
                        [
                            [
                                r["stage"],
                                f"{r['frozen_fraction']:.1%}",
                                r["label_changes"],
                                r["frozen_rgb_changes"],
                                round(r["mean_rgb_l2"], 2),
                            ]
                            for r in diag["rounds"]
                        ],
                    )
                )
            details.append(f'<a href="{p}/{f.name}/metrics.json">本组记录</a></details>')
        page.append(
            table(
                [
                    "方法",
                    "非空标签",
                    "连通块",
                    "小块(<16 px)",
                    "RGB 均值",
                    "RGB P90",
                    "ΔE76 均值",
                    "内部边长(px)",
                ],
                rows,
            )
        )
        page.extend(details)
    synth = json.loads((OUT / "known_reference/metrics.json").read_text())
    page.extend(
        [
            "<h2>已知真实接触面的对照</h2><p>八组配色相位和纹理扰动。真实边界与提取轮廓按 1.5 像素容差匹配。表中各项分别按八组结果取均值。</p>",
            img("known_reference/known_contacts.png", "同一结构在不同分档下的轮廓和两种冻结候选"),
            table(
                ["方法", "精确率", "召回率", "F1", "透镜召回率", "窄层召回率", "平均 RGB 残差"],
                [
                    [k]
                    + [
                        round(s[f], 3)
                        for f in (
                            "precision",
                            "recall",
                            "f1",
                            "lens_recall",
                            "ribbon_recall",
                            "rgb_l2",
                        )
                    ]
                    for k, s in synth["means"].items()
                ],
            ),
            "</html>",
        ]
    )
    (OUT / "report.html").write_text("\n".join(page), encoding="utf8")


if __name__ == "__main__":
    main()
