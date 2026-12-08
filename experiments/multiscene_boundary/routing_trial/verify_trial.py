"""Cross-check saved candidate rasters, reproduce overlays and join blinded visual verdicts."""

import csv
import json
from html import escape

import numpy as np
from PIL import Image

from evaluate import geometry, judge
from prepare import HERE, OUT, ROOT, load_json, sha


def verify_input(case, arrays):
    lineage = load_json(ROOT / case["lineage"])
    box = tuple(case["context_bbox"])
    x0, y0, x1, y1 = box
    clean = np.asarray(Image.open(ROOT / lineage["denoised"]).convert("RGB").crop(box))
    np.testing.assert_array_equal(clean, arrays["rgb"])
    with np.load(ROOT / lineage["labels"]) as data:
        np.testing.assert_array_equal(data["labels"][y0:y1, x0:x1], arrays["reference"])
    if "prior" in case:
        assert sha(ROOT / case["prior"]) == case["prior_sha256"]
        with np.load(ROOT / case["prior"]) as data:
            np.testing.assert_array_equal(data["labels"][y0:y1, x0:x1], arrays["labels"])
    return clean


def comparison_page(cases, metrics, rows):
    titles = {"fixed": "固定修法", "reviewer": "独立审阅者选法", "agent": "视觉 agent 选法"}
    names = {
        "split": "补分区",
        "relocate": "移动已有界面",
        "despike": "去尖刺",
        "keep": "保留",
        "defer": "交人工",
    }
    statuses = {
        "pass": "达标",
        "partial": "部分改善",
        "failed": "未达标",
        "no_op": "未改变分区",
        "missing_defer": "未交人工",
        "changed_preservation_target": "改动了保留目标",
        "abstained": "暂缓",
        "ineligible": "不可计分",
    }
    visual_names = {
        "adequate": "可接受",
        "partial": "部分改善",
        "adverse": "变差",
        "unchanged": "与输入相近",
        "uncertain": "无法确认",
    }
    page = [
        """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>边界修正三组对照</title>
<style>body{max-width:1400px;margin:auto;padding:20px;font:16px/1.5 system-ui;color:#152c36}
table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #c7d5d7;vertical-align:top}
img{width:100%;max-width:280px;image-rendering:pixelated}th{text-align:left;background:#e3edee}
a{color:#155d72}small{display:block}</style><h1>边界修正三组对照</h1>
<p>比较同一局部的修前与三组修后结果。粉色线为当前界面。点击小图查看原尺寸，点窗口编号看降噪输入、修补掩膜和可编辑框。两组选法者使用同一图包，均为独立 agent。补分区、重定位、去尖刺、保留、转人工的实现对所有案例固定。</p>
<p>严格达标要求可编辑且未修补像素上的分区误差和界面误差都至少减半，并且 1 像素容差下的界面 F1 ≥ 0.90。薄尖要求保形，遮挡要求明确交人工。盲审结果描述图形变化，保留与交人工产生相同的像素。</p>
<p><a href="adjudication.csv">逐窗量测与盲审判断</a> · <a href="reference_paste.json">冻结边缘对评分的影响</a> · <a href="geometry/comparison.png">整图样条与尖端截面</a> · <a href="verification.json">复核结果</a></p>"""
    ]
    for fold, heading in (("holdout", "整图留出"), ("dev", "开发图 ph01")):
        case_ids = [k for k, v in cases.items() if v["fold"] == fold]
        selected = {(r["id"], r["group"]): r for r in rows if r["fold"] == fold}
        counts = [
            f"{label} {sum(selected[k, group]['status'] == 'pass' for k in case_ids)}/{len(case_ids)}"
            for group, label in titles.items()
        ]
        page.append(f"<h2>{heading}</h2><p>严格达标窗口数　{'，'.join(counts)}</p>")
        page.append(
            "<table><tr><th>窗口</th><th>修前</th>"
            + "".join(f"<th>{x}</th>" for x in titles.values())
            + "</tr>"
        )
        for cid in case_ids:
            panel = escape(cases[cid]["panel"])
            pic = f"candidates/{cid}/baseline_boundaries.png"
            board = selected[cid, "fixed"]["board"]
            page.append(
                f'<tr><td><a href="packets/agent/{cid}.png">{cid}</a><small>{panel}</small><a href="blind_outcomes/{board}">匿名全候选</a></td><td><a href="{pic}"><img src="{pic}"></a></td>'
            )
            for group in titles:
                row = selected[cid, group]
                action = row["action"]
                pic = f"candidates/{cid}/{action}_boundaries.png"
                residual = metrics["cases"][cid]["outcomes"][action]["color"]["target"][
                    "overlay_l2"
                ]["mean"]
                page.append(
                    f'<td><b>{names[action]}</b> · {statuses.get(row["status"], row["status"])}<br><a href="{pic}"><img src="{pic}"></a><small>盲审：{visual_names.get(row["visual"], row["visual"])} · 叠图平均色差 {residual:.2f}</small></td>'
                )
            page.append("</tr>")
        page.append("</table>")
    (OUT / "comparison.html").write_text("\n".join(page) + "</html>", encoding="utf8")


def main():
    metrics = load_json(OUT / "counterfactuals.json")
    manifest = load_json(OUT / "manifest.json")
    assert sha(OUT / "manifest.json") == metrics["manifest_sha256"]
    assert sha(HERE / "operators.py") == metrics["operator_sha256"]
    cases = {c["id"]: c for c in manifest["cases"]}
    papers = {
        fold: {c["panel"].split("_")[0] for c in cases.values() if c["fold"] == fold}
        for fold in ("dev", "holdout")
    }
    assert papers["dev"].isdisjoint(papers["holdout"])
    groups = {
        "reviewer": "peer_choices.json",
        "agent": "agent_choices.json",
        "reference_assisted": "reviewer_choices.json",
    }
    choices = {name: load_json(HERE / fname) for name, fname in groups.items()}
    for group in choices.values():
        assert set(group) == set(cases)
    board_key = load_json(OUT / "private/board_key.json")
    visual = load_json(HERE / "outcome_review.json")
    assert set(visual) == set(board_key)
    board_by_case = {v["id"]: (name, v["slots"]) for name, v in board_key.items()}
    assert set(board_by_case) == set(cases)
    rows = []
    candidate_count = 0
    feasibility = {}
    for cid, case in cases.items():
        entry = metrics["cases"][cid]
        path = OUT / "cases" / cid / "input.npz"
        assert sha(path) == entry["input_sha256"]
        with np.load(path) as data:
            clean = verify_input(case, data).astype(np.float32)
            initial = data["labels"]
            frozen = ~data["editable"] | data["repair"]
            if case["mode"] in ("replay", "injected"):
                ref = data["reference"]
                ideal = np.where(frozen, initial, ref)
                score = geometry(ideal, ref, ~frozen)
                qa = {
                    "changed_pixels": int(np.sum(ideal != initial)),
                    "immutable_changed": 0,
                    "same_partition": not np.any(ideal != initial),
                }
                feasibility[cid] = {
                    "frozen_mismatches_in_edit_box": int(
                        np.sum(data["editable"] & frozen & (ref != initial))
                    ),
                    "exact_visible_reference_paste": score,
                    "primary_status_of_visible_reference_paste": judge(
                        case["kind"], "split", score, entry["outcomes"]["baseline"]["geometry"], qa
                    ),
                }
        folder = OUT / "candidates" / cid
        for op, obj in entry["outcomes"].items():
            with np.load(folder / f"{op}.npz") as candidate:
                pred = candidate["labels"]
                np.testing.assert_array_equal(pred[frozen], initial[frozen])
                assert np.count_nonzero(pred != initial) == obj["qa"]["changed_pixels"]
                for suffix, field in (
                    ("solid", "rgb_l2"),
                    ("overlay", "overlay_l2"),
                ):
                    render = np.asarray(Image.open(folder / f"{op}_{suffix}.png").convert("RGB"))
                    dist = np.sqrt(np.sum((render - clean) ** 2, axis=2))
                    np.testing.assert_allclose(dist, candidate[field], rtol=1e-6)
                if op in ("keep", "defer", "baseline"):
                    np.testing.assert_array_equal(pred, initial)
                else:
                    candidate_count += 1
        board, mapping = board_by_case[cid]
        verdict = visual[board]
        assert set(verdict["slots"]) == set(mapping)
        for name in ("fixed", *groups):
            op = "relocate" if name == "fixed" else choices[name][cid]["action"]
            slot = next(k for k, v in mapping.items() if v == op)
            out = entry["outcomes"][op]
            passes = [
                k for k, v in entry["outcomes"].items() if k != "baseline" and v["status"] == "pass"
            ]
            rows.append(
                dict(
                    id=cid,
                    panel=case["panel"],
                    fold=case["fold"],
                    kind=case["kind"],
                    mode=case["mode"],
                    group=name,
                    action=op,
                    status=out["status"],
                    passing_alternatives="|".join(passes),
                    visual=verdict["slots"][slot],
                    visual_requires_human=verdict["requires_human"],
                    board=board,
                    slot=slot,
                    note=verdict["note"],
                )
            )
    with (OUT / "adjudication.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "reference_paste.json").write_text(json.dumps(feasibility, indent=2), encoding="utf8")
    verified = {
        "windows": len(cases),
        "candidate_grids_plus_baselines": 6 * len(cases),
        "editing_candidates": candidate_count,
        "group_case_pairs": len(rows),
        "sources": {k: sorted(v) for k, v in papers.items()},
        "choice_and_verdict_sha256": {
            f: sha(HERE / f) for f in [*groups.values(), "outcome_review.json"]
        },
        "checks": [
            "disjoint source families",
            "source and archive pixel identity",
            "unchanged pixels outside editable and on repair mask",
            "both denoised RGB residual arrays agree with saved images",
            "all anonymous outcome letters joined to frozen choices",
        ],
    }
    (OUT / "verification.json").write_text(json.dumps(verified, indent=2), encoding="utf8")
    comparison_page(cases, metrics, rows)
    print(json.dumps(verified, ensure_ascii=False))


if __name__ == "__main__":
    main()
