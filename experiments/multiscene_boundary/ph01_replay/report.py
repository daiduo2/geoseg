"""Summarize the recorded session clocks without rerunning or retiming the reviewer."""

import json
from datetime import datetime
from html import escape

from replay import HERE, OUT, digest, read


def main():
    rows = []
    records = {}
    prior_end = None
    stages = [
        ("search", "独立找问题", HERE/"blind.json"),
        ("judge", "与历史核对、判断处置", HERE/"judgment.json"),
        ("edit", "录入控制点、保存并复核", HERE/"edit_clock.json"),
    ]
    for stage, title, path in stages:
        record = read(path)
        start, end = (datetime.fromisoformat(record[k]) for k in ("start_utc", "end_utc"))
        assert start <= end and (prior_end is None or prior_end <= start)
        prior_end = end
        seconds = (end-start).total_seconds()
        records[stage] = {k: record[k] for k in ("start_utc", "end_utc")}
        records[stage].update(seconds=round(seconds, 3), record_sha256=digest(path))
        rows.append(f'<tr><td>{title}</td><td>{seconds:.1f} 秒</td>'
                    f'<td><a href="../../ph01_replay/{path.name}">原始记录</a></td></tr>')
    (OUT/"timing.json").write_text(json.dumps(records, indent=2)+"\n", encoding="utf-8")
    notes = "".join(f"<li><b>{escape(x['id'])}</b>　{escape(x['问题'])}</li>"
                    for x in read(HERE/"blind.json")["findings"])
    page = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ph01 整图回放</title>
<style>body{{max-width:1080px;margin:24px auto;padding:0 16px;color:#243640;font:16px/1.55 system-ui}} img{{max-width:100%}} th,td{{padding:4px 12px;text-align:left;border-bottom:1px solid #ccd6d9}}li{{margin-bottom:6px}}</style>
<h1>ph01 整图回放</h1>
<h2>补后整图残差审计</h2><p>先看<a href="residual/heat.png">纯残差图</a>。独立审阅者在这里锁定五个疑点窗和一个低残差对照，再与降噪底图和保存的边界核对。</p>
<p><a href="residual/whole.png">整图残差与重建</a> · <a href="residual/windows.png">六窗复核图</a> · <a href="../../README.md#ph01-residual">逐窗结论</a></p>
<h2>整图补点回放</h2><p>三列依次是本轮使用的降噪底图、审阅前的平滑共享边、补点后从保存曲线画出的共享边。点击查看原尺寸。</p>
<a href="whole.png"><img src="whole.png" alt="整张降噪裁图及补点前后对照"></a>
<h2>三处实际补点</h2><p>放大图从上到下依次是左翼蓝灰／浅紫、浅紫／灰紫以及左下锈棕／橄榄接触。每段设两个控制点，保留两侧已有曲线。100 条内部界面中有 3 条局部改变。上部碎面、下缘重边、左下裁边细条仍需核实面归属，中央竖纹遮挡的延伸待解释。</p><a href="detail.png"><img src="detail.png" alt="三处短折返的局部放大"></a>
<h2>实测耗时</h2><table><tr><th>环节</th><th>墙钟时间</th><th>记录</th></tr>{''.join(rows)}</table>
<p>审阅与判断由同一独立视觉 agent 完成，执行 agent 录入并复核修改。三段独立计时，包含段内工具调用，准备实验和整理报告另计。时间仅代表本次代理操作。</p>
<h2>盲查所见</h2><ul>{notes}</ul><p><a href="../../ph01_replay/judgment.json">解盲后的逐项判断</a> · <a href="../../ph01_replay/edits.json">可修改的控制点记录</a> · <a href="metrics.json">修改前后量测</a> · <a href="curves_after.npz">补后整图曲线</a> · <a href="../../README.md#ph01-full-replay">实验索引与结论</a></p></html>"""
    (OUT/"index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
