"""Join both frozen blind ballots to v1. Run with python report.py after both arrive."""

import argparse
import base64
import hashlib
import json
from html import escape
from pathlib import Path
from statistics import mean

import numpy as np


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent.parent / "runs" / "routing_trial"
DISPLAY = ("keep", "despike", "relocate")
PRE = ("agent", "reviewer")
POST = ("primary", "replicate")
NAMES = dict(baseline="修前输入", agent="修前自主", reviewer="修前同伴",
             primary="修后主选", replicate="修后复选", keep="保留", despike="去尖刺",
             relocate="重定位", split="补分区", defer="交人工")
STATUS = dict(failed="未达标", partial="部分改善", no_op="未改变分区",
              missing_defer="未满足遮挡交接条件", changed_preservation_target="保形失败",
              abstained="暂缓", ineligible="不可计分", unsafe="改动冻结区")
STATUS["pass"] = "达标"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    actual = digest(path.read_bytes())
    require(actual == expected, f"SHA-256 mismatch: {path}")
    return actual


def read_json(path, sources):
    data = path.read_bytes()
    sources[path.name] = digest(data)

    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"Duplicate JSON key in {path}")
        return obj

    return json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique)


def decode(key, ballots, ids, root):
    require(set(key) == set(POST), "Expected primary and replicate keys")
    decoded = {cid: {} for cid in ids}
    for role in POST:
        require(key[role].keys() == ballots[role].keys(), f"{role}: incomplete or extra ballots")
        for stem, record in key[role].items():
            cid, slots = record["case"], record["slots"]
            require(cid in ids and role not in decoded[cid], f"{role}: unknown or duplicate {cid}")
            require(set(slots) == set("ABC") and set(slots.values()) == set(DISPLAY),
                    f"Invalid slots: {role}/{stem}")
            require(stem and Path(stem).name == stem, f"Invalid filename stem: {stem}")
            pick = ballots[role][stem]
            equiv = pick.get("equivalent", [])
            require(pick.get("choice") in slots and type(pick.get("handoff")) is bool
                    and isinstance(pick.get("reason"), str) and pick["reason"].strip()
                    and isinstance(equiv, list) and all(s in slots for s in equiv),
                    f"Invalid ballot: {role}/{stem}")
            checked(root / "packets" / role / f"{stem}.png", record["board_sha256"])
            decoded[cid][role] = {
                **pick, "action": slots[pick["choice"]], "equivalent_actions": [slots[s] for s in equiv],
                "stem": stem, "slots": slots, "board_sha256": record["board_sha256"],
            }
        require(all(role in pair for pair in decoded.values()), f"{role}: missing cases")
    return decoded


def case_results(v1, cid, rec, focus, replay, post):
    path = v1 / "cases" / cid / "input.npz"
    checked(path, rec["input_sha256"])
    if focus:
        require(focus["input_sha256"] == rec["input_sha256"], f"{cid}: geometry input mismatch")
    if replay:
        require(replay["input_sha256"] == rec["input_sha256"], f"{cid}: replay input mismatch")
    with np.load(path, allow_pickle=False) as archive:
        initial = archive["labels"]
    actions, grids = {}, {}
    for action, outcome in rec["outcomes"].items():
        path = v1 / "candidates" / cid / f"{action}.npz"
        fingerprint = digest(path.read_bytes())
        if action in DISPLAY:
            for expected in (focus.get("candidate_file_sha256"), replay.get("saved_candidate_file_sha256")):
                if expected:
                    require(fingerprint == expected[action], f"{cid}/{action}: candidate hash mismatch")
        with np.load(path, allow_pickle=False) as archive:
            grid = archive["labels"]
        require(grid.shape == initial.shape, f"{cid}/{action}: wrong shape")
        changed = int(np.count_nonzero(grid != initial))
        require(changed == outcome["qa"]["changed_pixels"], f"{cid}/{action}: changed pixel mismatch")
        if action in ("baseline", "keep", "defer"):
            require(changed == 0, f"{cid}/{action}: expected original raster")
        grids[action] = grid
        actions[action] = {
            "shown": action in DISPLAY, "v1_status": outcome["status"], "geometry": outcome["geometry"],
            "qa": outcome["qa"], "target_overlay_l2": outcome["color"]["target"]["overlay_l2"],
            "target_rgb_l2": outcome["color"]["target"]["rgb_l2"], "candidate_sha256": fingerprint,
        }
    for action, grid in grids.items():
        differences = {a: int(np.count_nonzero(grid != g)) for a, g in grids.items()}
        actions[action]["different_pixels"] = differences
        actions[action]["identical_rasters"] = [a for a, n in differences.items() if n == 0]

    case = rec["case"]
    choices = {}
    for role in (*PRE, *POST):
        choice = post[role] if role in POST else rec["groups"][role]
        action = choice["action"]
        handoff = choice["handoff"] if role in POST else action == "defer"
        status = actions[action]["v1_status"]
        # Occlusion requires BOTH explicit handoff and the unmodified raster.
        proposed = status
        if handoff and case["kind"] == "occlusion" and "baseline" in actions[action]["identical_rasters"]:
            proposed = actions["defer"]["v1_status"]
        held = "defer" if handoff else action
        choices[role] = {
            **choice, "handoff": handoff, "candidate_status": status, "proposed_status": proposed,
            "if_held_action": held, "if_held_status": actions[held]["v1_status"],
            "automatic_edit": not handoff and actions[action]["qa"]["changed_pixels"] > 0,
        }
        if role in POST:
            checks = []
            for slot in choice.get("equivalent", []):
                if slot != choice["choice"]:
                    other = choice["slots"][slot]
                    pixels = actions[action]["different_pixels"][other]
                    checks.append({"slot": slot, "action": other, "identical": pixels == 0,
                                   "different_pixels": pixels})
            choices[role]["equivalence_checks"] = checks

    def compare(left, right):
        a, b = choices[left], choices[right]
        return {"same_method": a["action"] == b["action"],
                "same_raster": b["action"] in actions[a["action"]]["identical_rasters"],
                "different_pixels": actions[a["action"]]["different_pixels"][b["action"]],
                "same_handoff": a["handoff"] == b["handoff"]}

    comparisons = {f"{p}/{q}": compare(p, q) for p in PRE for q in POST}
    comparisons["primary/replicate"] = compare(*POST)
    return {**{k: case[k] for k in ("panel", "fold", "kind", "mode")}, "eligible": rec["eligible"],
            "common_menu": all(choices[p]["action"] in DISPLAY for p in PRE),
            "input_sha256": rec["input_sha256"], "actions": actions, "choices": choices,
            "comparisons": comparisons, "landmarks": focus.get("results")}


def summarize(rows):
    eligible = [r for r in rows if r["eligible"]]
    summary = {"cases": len(rows), "eligible": len(eligible), "arms": {}, "agreement": {}}
    for role in ("baseline", *PRE, *POST):
        chosen = [(r, r["choices"].get(role, {"action": "baseline", "handoff": False,
                   "proposed_status": r["actions"]["baseline"]["v1_status"],
                   "if_held_status": r["actions"]["baseline"]["v1_status"], "if_held_action": "baseline",
                   "automatic_edit": False})) for r in rows]
        arm = summary["arms"][role] = {}
        for scenario, action_key, status_key in (("proposed", "action", "proposed_status"),
                                                 ("if_held", "if_held_action", "if_held_status")):
            selected = [(r, r["actions"][c[action_key]]) for r, c in chosen]
            repairs = [a["geometry"] for r, a in selected
                       if r["eligible"] and r["kind"] in ("offset", "spike", "miss")]
            color = [a["target_overlay_l2"]["mean"] for _, a in selected if a["target_overlay_l2"]["mean"] is not None]
            arm[scenario] = {
                "pass": sum(r["eligible"] and c[status_key] == "pass" for r, c in chosen),
                "mean_target_overlay_l2": mean(color) if color else None, "color_windows": len(color),
                "repair_windows": len(repairs),
                **{f"repair_mean_{k}": mean(g[k] for g in repairs) if repairs else None
                   for k in ("area_error_fraction", "edge_error", "f1")},
            }
        arm["handoff"] = sum(c["handoff"] for _, c in chosen)
        arm["automatic_edits"] = sum(c["automatic_edit"] for _, c in chosen)
        arm["candidate_pass"] = sum(r["eligible"] and r["actions"][c["action"]]["v1_status"] == "pass"
                                    for r, c in chosen)
    if rows:
        for pair in rows[0]["comparisons"]:
            summary["agreement"][pair] = {k: sum(r["comparisons"][pair][k] for r in rows)
                                          for k in ("same_method", "same_raster", "same_handoff")}
    return summary


def collect(root, ballots_dir):
    v1 = root.parent / "v1"
    sources = {}
    ballots = {role: read_json(ballots_dir / f"{role}.json", sources) for role in POST}
    old = read_json(v1 / "evaluation.json", sources)
    geo = read_json(v1 / "geometry/measurements.json", sources)
    replay = read_json(root / "replay.json", sources) if (root / "replay.json").exists() else None
    for source in [geo] + ([replay] if replay else []):
        for k in ("manifest_sha256", "operator_sha256"):
            require(source[k] == old[k], f"Inconsistent {k}")
    decoded = decode(read_json(root / "key.json", sources), ballots, old["cases"].keys(), root)
    for role in PRE:
        source = old["choice_files"][role]
        frozen = read_json(HERE.parent / source["file"], sources)
        require(sources[source["file"]] == source["sha256"], f"Changed pre-repair ballot: {role}")
        require(all(frozen[cid]["action"] == r["groups"][role]["action"] for cid, r in old["cases"].items()),
                f"v1 action mismatch: {role}")
    cases = {cid: case_results(v1, cid, rec, geo["cases"].get(cid, {}),
                               replay["cases"][cid] if replay else {}, decoded[cid])
             for cid, rec in old["cases"].items()}
    summaries = {}
    for name, rows in (("all", list(cases.values())), ("common", [r for r in cases.values() if r["common_menu"]])):
        summaries[name] = {fold: summarize([r for r in rows if fold == "all" or r["fold"] == fold])
                           for fold in ("all", "dev", "holdout")}
    return {"sources_sha256": sources, "v1_rules": old["rules"], "cases": cases, "summaries": summaries}


def fmt(value):
    return "—" if value is None else f"{value:.3f}".rstrip("0").rstrip(".")


def table(headers, rows):
    def row(cells, tag):
        return "<tr>" + "".join(f"<{tag}>{cell}</{tag}>" for cell in cells) + "</tr>"
    return ('<div class="scroll"><table><thead>' + row(headers, "th") + "</thead><tbody>" +
            "".join(row(cells, "td") for cells in rows) + "</tbody></table></div>")


def encoded(data):
    return base64.b64encode(data).decode("ascii")


def image(path, caption):
    return f'<img alt="{escape(caption)}" src="data:image/png;base64,{encoded(path.read_bytes())}">'


def json_bytes(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf8")


def download(name, label, data):
    return f'<a download="{escape(name)}" href="data:application/json;base64,{encoded(data)}">{escape(label)}</a>'


def score_table(summaries):
    rows = []
    for fold, title in (("all", "合计"), ("dev", "开发"), ("holdout", "留出")):
        s = summaries[fold]
        for role, arm in s["arms"].items():
            p, h = arm["proposed"], arm["if_held"]
            n = s["eligible"]
            rows.append((title, NAMES[role], f'{arm["candidate_pass"]}/{n}', f'{p["pass"]}/{n}',
                         f'{h["pass"]}/{n}', arm["handoff"], arm["automatic_edits"],
                         fmt(p["mean_target_overlay_l2"]), fmt(h["mean_target_overlay_l2"]),
                         fmt(p["repair_mean_area_error_fraction"]), fmt(p["repair_mean_edge_error"]),
                         fmt(p["repair_mean_f1"])))
    return table(("图组", "决策时点", "候选达标", "提案达标", "扣留后达标", "交人工", "可自动改动",
                  "提案色差", "扣留后色差", "修复窗面积误差率", "界面误差", "F1"), rows)


def focus_section(cid, case, v1):
    roles = ("baseline", *PRE, *POST)
    names = [case["choices"][role]["action"] if role != "baseline" else "keep" for role in roles]
    actions = [case["actions"][a] for a in names]
    rows = [("动作", *(NAMES[a] for a in names)),
            ("候选界面", *(image(v1 / f"candidates/{cid}/{a}_boundaries.png", NAMES[a]) for a in names))]
    landmarks = case["landmarks"]
    if cid == "R6":
        fields = [("residual_px", "界面垂向偏移")]
        caption = "在 x=98.5 处量取 5/7 接触线相对已审参考的垂向偏移，向下为正。"
    else:
        fields = [("tip_x", "尖端 x"), ("width_at_339.5", "x=339.5 厚度"), ("width_at_345.5", "x=345.5 厚度")]
        caption = "沿透镜体向右追踪尖端，再在两个固定横坐标量取厚度。"
    for metric, title in fields:
        for stage, label in (("exact", "栅格"), ("fit", "整图样条")):
            ref = landmarks["reference"]["panel"][stage][metric]
            rows.append((f"{title} · {label}（参考 {fmt(ref)} px）",
                         *(fmt(landmarks[a]["panel"][stage][metric]) for a in names)))
    for key, label in (("area_error", "面积误差 px"), ("edge_error", "界面误差"), ("f1", "1 px 容差 F1")):
        rows.append((label, *(fmt(a["geometry"][key]) for a in actions)))
    rows.extend([("整窗严格结果", *(STATUS[a["v1_status"]] for a in actions)),
                 ("叠图 RGB 平均色差", *(fmt(a["target_overlay_l2"]["mean"]) for a in actions)),
                 ("与修前自主标签相差 px", *(a["different_pixels"][names[1]] for a in actions))])
    if cid == "R6":
        before, after = (landmarks[a]["panel"]["exact"]["residual_px"] for a in (names[1], names[3]))
        caption += (f" 修前自主所选界面的偏移为 {fmt(before)} px，主选为 {fmt(after)} px。"
                    f"主选在整个窗口的严格结果为「{STATUS[actions[3]['v1_status']]}」。")
    else:
        dx = landmarks["relocate"]["panel"]["exact"]["tip_x"] - landmarks["reference"]["panel"]["exact"]["tip_x"]
        caption += (f" 主选与复选的标签相差 {actions[3]['different_pixels'][names[4]]} px。"
                    f"重定位会使尖端沿 x 移动 {fmt(dx)} px，其叠图色差为 "
                    f"{fmt(case['actions']['relocate']['target_overlay_l2']['mean'])}。")
    return f"<h3>{cid}</h3><p>{caption}</p>" + table(("指标", *(NAMES[r] for r in roles)), rows)


def case_section(cid, case):
    choices = case["choices"]
    header = f'{cid} · {escape(case["panel"])} · {escape(case["kind"])}'
    rows = []
    for role, c in choices.items():
        rows.append((NAMES[role], c.get("choice", "—"), NAMES[c["action"]],
                     "是" if c["handoff"] else "否", STATUS[c["candidate_status"]], STATUS[c["proposed_status"]],
                     STATUS[c["if_held_status"]], escape(c["reason"] if role in POST else c["rationale"])))
    picks = table(("选择者", "槽位", "动作", "交人工", "候选", "提案", "扣留后", "原始理由"), rows)
    rows = []
    for action, a in case["actions"].items():
        g = a["geometry"] or {}
        rows.append((NAMES[action], "是" if a["shown"] else "否", STATUS[a["v1_status"]],
                     a["qa"]["changed_pixels"], g.get("area_error", "—"), g.get("edge_error", "—"),
                     fmt(g.get("f1")), fmt(a["target_overlay_l2"]["mean"]),
                     "、".join(NAMES[k] for k in a["identical_rasters"] if k != action) or "—"))
    candidates = table(("动作", "本次展示", "v1 严格结果", "改动 px", "面积误差 px", "界面误差", "F1",
                        "叠图色差", "逐像素相同的其他输出"), rows)
    data = download(f"{cid}.json", "下载本窗 JSON", json_bytes(case))
    return f'<details id="case-{cid}"><summary>{header}</summary>{data}{picks}{candidates}</details>'


def render(data, root, raw):
    cases, sums = data["cases"], data["summaries"]
    v1 = root.parent / "v1"
    eq_rows = []
    held_rows = []
    for cid, r in cases.items():
        for role in POST:
            c = r["choices"][role]
            if c["handoff"]:
                pixels = r["actions"][c["action"]]["qa"]["changed_pixels"]
                held_rows.append((cid, NAMES[role], NAMES[c["action"]], pixels,
                                  STATUS[c["proposed_status"]], STATUS[c["if_held_status"]]))
            for item in c["equivalence_checks"]:
                eq_rows.append((cid, NAMES[role], c["choice"], item["slot"], NAMES[c["action"]],
                                NAMES[item["action"]], item["different_pixels"]))
    agrees = sums["all"]["all"]["agreement"]["primary/replicate"]
    n = len(cases)
    identical = sum(row[-1] == 0 for row in eq_rows)
    body = [
        "<h1>看到修后候选，边界选择改变了吗？</h1>",
        f"<p>在同一批 {n} 个窗口上，主选与复选有 <b>{agrees['same_method']}/{n}</b> 选了同一方法，"
        f"<b>{agrees['same_raster']}/{n}</b> 得到了逐像素相同的标签，"
        f"<b>{agrees['same_handoff']}/{n}</b> 对是否交人工意见相同。复选重复使用相同图像与候选，只改变匿名编号和排列。"
        "统计单位为窗口，两份选择共享同一批测试图像。</p>",
        download("results.json", "下载全套结果与来源哈希（JSON）", raw),
        "<h2>R6 与 D2 的局部几何</h2>",
        *(focus_section(cid, cases[cid], v1) for cid in ("R6", "D2")),
        image(v1 / "geometry/comparison.png", "D2 和 R6 的参考、保留、重定位和去尖刺几何截面"),
        "<p>上图蓝线为栅格界面，黄线为固定样条，白色虚线为测量截面。参考与三个动作均采用相同量法。</p>",
        "<h2>全部窗口的严格计分</h2><p>修复窗要求可编辑且未修补区域的面积和界面误差均至少减半，"
        "1 px 容差 F1 ≥ 0.90，同时改动分区并保住冻结像素。尖端和完好窗须保形。"
        "遮挡窗须明确交人工且标签逐像素未动。色差取目标区内降噪 RGB 与 50% 叠图之间的欧氏距离，先逐窗平均，再等权汇总。"
        "面积误差率、精确界面误差数和 F1 只在具备参考且可评分的修复窗上取平均。</p>",
        "<p>“候选”按动作本身计分。“提案”同时检查所选栅格与交接声明。“扣留后”假设交人工的窗口保留输入并执行 defer，"
        "其余窗口采用所选栅格。“可自动改动”仅计未请求人工且确实改变像素的选择。各项均为冻结候选的离线评估。</p>",
        score_table(sums["all"]),
        "<details><summary>查看请求人工的每个提案及扣留后结果</summary>",
        table(("窗口", "选择者", "提案动作", "相对输入改动 px", "提案严格结果", "保留输入并交人工"), held_rows),
        "</details>",
        "<h2>相同动作菜单上的配对比较</h2><p>仅纳入修前自主与同伴所选动作都在保留、去尖刺、重定位之内的窗口。"
        "修前只看输入，修后可看候选，决策时可见的信息仍有差别。计入窗口为 "
        + "、".join(cid for cid, r in cases.items() if r["common_menu"]) + "。其余窗口的补分区与交人工结果列在逐窗明细中。</p>",
        score_table(sums["common"]),
        "<details><summary>查看修前所选动作超出本次菜单的窗口</summary>",
        table(("窗口", "修前自主", "修前同伴", *(NAMES[a] for a in (*DISPLAY, "split", "defer"))),
              ((cid, *(NAMES[r["choices"][role]["action"]] for role in PRE),
                *(STATUS[r["actions"][a]["v1_status"]] for a in (*DISPLAY, "split", "defer")))
               for cid, r in cases.items() if not r["common_menu"])),
        "</details>",
        "<h2>视觉等效与标签像素</h2>"
        f"<p>对两位选择者明确列出的每个其他等效槽位，将它与该票首选逐像素比较。"
        f"{identical}/{len(eq_rows)} 项完全相同。相差像素数覆盖整个标签裁片。</p>",
        table(("窗口", "选择者", "首选槽", "等效槽", "首选动作", "声明等效的动作", "相差 px"), eq_rows),
        "<h2>逐窗结果</h2>",
    ]
    rows = []
    for cid, r in cases.items():
        labels = []
        for role in (*PRE, *POST):
            c = r["choices"][role]
            labels.append(f'{NAMES[c["action"]]} · {STATUS[c["proposed_status"]]}'
                          + (" · 交人工" if c["handoff"] and c["action"] != "defer" else ""))
        rows.append((cid, "开发" if r["fold"] == "dev" else "留出", *labels,
                     r["comparisons"]["primary/replicate"]["different_pixels"]))
    body.append(table(("窗口", "图组", *(NAMES[r] for r in (*PRE, *POST)), "主复选相差 px"), rows))
    body.extend(case_section(cid, r) for cid, r in cases.items())
    body.append(f"<h2>输入核验</h2><p>已核对 {n * len(POST)} 张板图与 key.json 的 SHA-256，"
                f"以及 {n} 份原始输入与 v1 的 SHA-256。逐窗数据保留槽位映射、候选归档哈希和原始选择理由。</p>")
    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>边界修正｜候选后选报告</title>
<style>body{margin:2rem auto;padding:0 1rem;max-width:76rem;font:16px/1.6 system-ui,sans-serif;color:#172d35}
h2{margin-top:2.5rem;border-bottom:2px solid #217064}table{border-collapse:collapse;font-size:.9rem;
width:100%;font-variant-numeric:tabular-nums}td,th{padding:.45rem;border-bottom:1px solid #ccd9d7;text-align:left}
th{background:#edf4f3}.scroll{overflow:auto;margin:.8rem 0 1.5rem}img{max-width:100%;height:auto}
td img{width:100%;min-width:90px;image-rendering:pixelated}summary{cursor:pointer;font-weight:600}
details{margin:.6rem 0}a{color:#006861}</style></head><body><main>""" + "\n".join(body) + "</main></body></html>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RUNS / "postselect_01")
    parser.add_argument("--ballots-dir", type=Path, default=HERE)
    args = parser.parse_args()
    data = collect(args.root, args.ballots_dir)
    raw = json_bytes(data)
    page = render(data, args.root, raw).encode("utf8")
    for name, payload in (("results.json", raw), ("index.html", page)):
        path = args.root / name
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(payload)
        tmp.replace(path)
    print(args.root / "index.html")


if __name__ == "__main__":
    main()
