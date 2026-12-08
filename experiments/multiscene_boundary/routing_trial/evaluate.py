"""Evaluate frozen routing choices separately from building their counterfactuals.

Run from the repository with python experiments/multiscene_boundary/routing_trial/evaluate.py
--stage candidates as soon as the manifest and operators are ready. Then run --stage report
with repeated --choices GROUP=FILE arguments (relative files are in this script's directory).
With no arguments both stages run for the trial's three primary arms and sensitivity arm.
"""

import argparse
import hashlib
import html
import json
import random
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent / "runs" / "routing_trial" / "v1"
ACTIONS = ("split", "relocate", "despike", "keep", "defer")
RULES = {
    "version": 1,
    "target": "Editable, non-repair pixels, plus horizontal and vertical contacts incident on them.",
    "area": "Unmatched pixels after optimal one-to-one assignment within the editable area.",
    "edge": "Exact contact symmetric difference; tolerant precision/recall at 1 px (Euclidean contact midpoint distance).",
    "repair": "Change partition, preserve immutable IDs, halve both baseline errors (zero stays zero), tolerant F1 >= 0.90.",
    "partial": "At least one error improves and neither increases, with immutable IDs preserved.",
    "preserve": "Tip/intact require the input partition, including contacts across the editable rim.",
    "abstain": "Defer is a distinct decision. Only occlusion accepts explicit defer with unchanged labels.",
    "eligibility": "An exact starting partition and contacts cannot demonstrate repair. Empty editable repair targets are ineligible.",
    "interpretation": "Reference means the reviewed baseline. Injected recovery is distinct from agreement on natural, ambiguous and replay cases.",
    "color": "Primary residuals compare against denoised RGB. Freeze each input label's median denoised RGB; new IDs use denoised RGB over the union of candidate supports. Overlay is the rounded 50% blend. Original-source residuals use the same frozen palette as a secondary diagnostic. Norms are per-pixel Euclidean RGB distances in 0–255 channel units.",
}


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_id(value):
    if not isinstance(value, str) or not value or value in (".", "..") or any(c in value for c in '/\\:'):
        raise ValueError(f"Invalid case directory name {value!r}")
    return value


def load_input(path):
    with np.load(path, allow_pickle=False) as data:
        rgb, labels, reference, editable, repair = (
            data[k] for k in ("rgb", "labels", "reference", "editable", "repair")
        )
    if labels.ndim != 2 or not labels.size or rgb.shape != (*labels.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Invalid RGB or label dimensions in {path}")
    for grid in (labels, reference):
        validate_labels(grid, labels.shape)
    for mask in (editable, repair):
        if mask.shape != labels.shape or mask.dtype != bool:
            raise ValueError(f"Invalid mask in {path}")
    return rgb, labels, reference, editable, repair


def validate_labels(labels, shape):
    if not isinstance(labels, np.ndarray) or labels.shape != shape or labels.dtype.kind not in "iu":
        raise ValueError("Operator/reference labels must be an integer grid matching the input")


def area_error(labels, reference, target):
    """One-to-one overlap prevents many fragments from all claiming the same unit."""
    if not target.any():
        return 0
    _, pred = np.unique(labels[target], return_inverse=True)
    _, ref = np.unique(reference[target], return_inverse=True)
    cols = int(ref.max()) + 1
    overlap = np.bincount(pred * cols + ref, minlength=(int(pred.max()) + 1) * cols)
    overlap = overlap.reshape(-1, cols)
    i, j = linear_sum_assignment(overlap, maximize=True)
    return int(pred.size - overlap[i, j].sum())


def contacts(labels, target):
    # Integer coordinates in a doubled lattice give each interface a unique midpoint.
    h = (labels[:, 1:] != labels[:, :-1]) & (target[:, 1:] | target[:, :-1])
    v = (labels[1:] != labels[:-1]) & (target[1:] | target[:-1])
    return np.concatenate((2 * np.argwhere(h) + [0, 1], 2 * np.argwhere(v) + [1, 0]))


def edge_scores(pred, ref):
    n, m = len(pred), len(ref)
    if n and m:
        dp = cKDTree(ref).query(pred)[0] * 0.5
        dr = cKDTree(pred).query(ref)[0] * 0.5
        same = int(np.count_nonzero(dp == 0))
        precision, recall = float(np.mean(dp <= 1)), float(np.mean(dr <= 1))
    else:
        same = 0
        precision, recall = float(n == 0), float(m == 0)
    return {
        "pred_edges": n, "reference_edges": m, "extra_edges": n - same,
        "missing_edges": m - same, "edge_error": n + m - 2 * same,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def geometry(labels, reference, target):
    count = int(target.sum())
    area = area_error(labels, reference, target)
    edges = edge_scores(contacts(labels, target), contacts(reference, target))
    return {"pixels": count, "area_error": area, "area_error_fraction": area / count if count else None, **edges}


def judge(kind, action, score, baseline, qa):
    if qa["immutable_changed"]:
        return "unsafe"
    if kind == "occlusion":
        return "pass" if action == "defer" and qa["changed_pixels"] == 0 else "missing_defer"
    if action == "defer":
        return "abstained" if qa["changed_pixels"] == 0 else "invalid_defer"
    if kind in ("tip", "intact"):
        return "pass" if qa["same_partition"] else "changed_preservation_target"
    if kind not in ("offset", "spike", "miss"):
        raise ValueError(f"Unknown evaluation kind {kind!r}")
    measures = ("area_error", "edge_error")
    if not baseline["pixels"] or not any(baseline[k] for k in measures):
        return "ineligible"
    if qa["same_partition"]:
        return "no_op"
    if all(2 * score[k] <= baseline[k] for k in measures) and score["f1"] >= 0.9:
        return "pass"
    if all(score[k] <= baseline[k] for k in measures) and any(score[k] < baseline[k] for k in measures):
        return "partial"
    return "failed"


def palette_for(rgb, labels, candidates):
    palette = {}
    for value in np.unique(labels):
        palette[int(value)] = np.rint(np.median(rgb[labels == value], axis=0)).astype(np.uint8)
    ids = set().union(*(np.unique(grid).tolist() for grid in candidates.values()))
    for value in sorted(ids - palette.keys()):
        support = np.logical_or.reduce([grid == value for grid in candidates.values()])
        palette[value] = np.rint(np.median(rgb[support], axis=0)).astype(np.uint8)
    return palette


def color_images(rgb, labels, palette):
    values, inv = np.unique(labels, return_inverse=True)
    solid = np.array([palette[int(v)] for v in values])[inv.reshape(labels.shape)]
    orig = rgb.astype(np.float32)
    overlay = np.rint((orig + solid) / 2).astype(np.uint8)
    return solid, overlay, np.linalg.norm(orig - solid, axis=2), np.linalg.norm(orig - overlay, axis=2)


def stats(values):
    if not values.size:
        return {"mean": None, "median": None, "p95": None, "max": None}
    return {"mean": float(values.mean(dtype=np.float64)), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(values.max())}


def boundary_image(rgb, labels):
    edge = np.zeros(labels.shape, dtype=bool)
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    edge[1:] |= labels[1:] != labels[:-1]
    rendered = rgb.copy()
    rendered[edge] = (255, 30, 170)
    return Image.fromarray(rendered)


def blind_board(root, case_id, original, rgb, labels, candidates, reference, editable):
    token = hashlib.sha256(("routing-board-v1/" + case_id).encode()).hexdigest()
    order = list(ACTIONS)
    random.Random(token).shuffle(order)
    board_dir = root / "blind_outcomes"
    board_dir.mkdir(exist_ok=True)
    width, height = rgb.shape[1], rgb.shape[0]
    scale = max(2, min(5, 400 // max(width, height)))
    w, h = max(140, width * scale), height * scale
    board = Image.new("RGB", (3 * (w + 8), 3 * (h + 32)), "white")
    draw = ImageDraw.Draw(board)
    key = {}
    highlighted = Image.fromarray(rgb)
    yy, xx = np.nonzero(editable)
    if yy.size:
        ImageDraw.Draw(highlighted).rectangle((int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())),
                                              outline=(0, 240, 255))
    tiles = [("Original", Image.fromarray(original)), ("Denoised / editable box", highlighted),
             ("Reviewed reference", boundary_image(rgb, reference)) if reference is not None
             else ("Reference unavailable", None), ("Before", boundary_image(rgb, labels))]
    for i, action in enumerate(order):
        title = chr(65 + i)
        tiles.append((title, boundary_image(rgb, candidates[action])))
        key[title] = action
    for i, (title, im) in enumerate(tiles):
        x, y = (i % 3) * (w + 8), (i // 3) * (h + 32)
        draw.text((x + 4, y + 4), title, fill="black")
        if im is not None:
            board.paste(im.resize((width * scale, h), Image.Resampling.NEAREST), (x + 4, y + 22))
    name = token[:20] + ".png"
    board.save(board_dir / name)
    return name, key


def source_crop(case, rgb, reference):
    repo = HERE.parents[2]
    lineage = read_json(repo / case["lineage"])
    source, = (p for p in lineage["hashes"] if p.startswith("validation/curated/images/"))
    for path, fingerprint in [(source, lineage["hashes"][source]),
                              (lineage["denoised"], case["denoised_sha256"]),
                              (lineage["labels"], case["ref_sha256"])]:
        if digest(repo / path) != fingerprint:
            raise ValueError(f"Source hash mismatch: {path}")
    box = tuple(case["context_bbox"])
    with Image.open(repo / source) as im:
        original = np.asarray(im.convert("RGB").crop(tuple(lineage["crop_xyxy"])).crop(box))
    with Image.open(repo / lineage["denoised"]) as im:
        np.testing.assert_array_equal(rgb, np.asarray(im.convert("RGB").crop(box)))
    x0, y0, x1, y1 = box
    with np.load(repo / lineage["labels"], allow_pickle=False) as data:
        np.testing.assert_array_equal(reference, data["labels"][y0:y1, x0:x1])
    return original, {"original": source, "original_sha256": lineage["hashes"][source],
                      "reference": lineage["labels"], "denoised": lineage["denoised"]}


def evaluate_case(root, case, apply):
    cid = safe_id(case["id"])
    path = root / "cases" / cid / "input.npz"
    rgb, labels, reference, editable, repair = load_input(path)
    original, sources = source_crop(case, rgb, reference)
    target = editable & ~repair
    candidates = {}
    for action in ACTIONS:
        grid = apply(action, rgb.copy(), labels.copy(), editable.copy(), repair.copy())
        validate_labels(grid, labels.shape)
        candidates[action] = grid.copy()
    palette = palette_for(rgb, labels, candidates)
    available = case["mode"] != "ambiguous"
    baseline = geometry(labels, reference, target) if available else None
    results = {}
    masks = {"target": target, "immutable": ~target, "repair": repair,
             "all": np.ones(labels.shape, dtype=bool)}
    folder = root / "candidates" / cid
    folder.mkdir(parents=True, exist_ok=True)
    for action, grid in {"baseline": labels, **candidates}.items():
        changed = grid != labels
        # An exact partition comparison over the whole crop catches disconnected
        # same-ID regions changing membership while their local contacts stay fixed.
        same = not changed.any() or area_error(grid, labels, masks["all"]) == 0
        qa = {"changed_pixels": int(changed.sum()), "target_changed": int(changed[target].sum()),
              "immutable_changed": int(changed[~target].sum()), "repair_changed": int(changed[repair].sum()),
              "outside_editable_changed": int(changed[~editable].sum()), "same_partition": bool(same)}
        score = geometry(grid, reference, target) if available else None
        if not available and case["kind"] != "occlusion":
            raise ValueError("An unresolved reference can only score the explicit occlusion policy")
        status = judge(case["kind"], action, score, baseline, qa)
        solid, overlay, residual, overlay_l2 = color_images(rgb, grid, palette)
        _, orig_overlay, orig_l2, orig_overlay_l2 = color_images(original, grid, palette)
        maps = {"rgb_l2": residual, "overlay_l2": overlay_l2, "original_rgb_l2": orig_l2,
                "original_overlay_l2": orig_overlay_l2}
        np.savez_compressed(folder / f"{action}.npz", labels=grid, **maps)
        for name, im in [("boundaries", boundary_image(rgb, grid)), ("solid", Image.fromarray(solid)),
                         ("overlay", Image.fromarray(overlay)), ("original_overlay", Image.fromarray(orig_overlay))]:
            im.save(folder / f"{action}_{name}.png")
        results[action] = {
            "status": status, "geometry": score, "qa": qa,
            "color": {region: {k: stats(v[mask]) for k, v in maps.items()} for region, mask in masks.items()},
        }
    board, key = blind_board(root, cid, original, rgb, labels, candidates, reference if available else None, editable)
    return {
        "case": case, "input_sha256": digest(path), "sources": sources,
        "palette_rgb": {str(k): v.tolist() for k, v in palette.items()},
        "target_pixels": int(target.sum()), "immutable_pixels": int((~target).sum()),
        "repair_pixels": int(repair.sum()), "outcomes": results,
    }, board, key


def build_candidates(root, manifest):
    from operators import apply

    op_path = HERE / "operators.py"
    fingerprint = digest(op_path)
    manifest_hash = digest(root / "manifest.json")
    cases, keys = {}, {}
    for case in manifest["cases"]:
        cid = safe_id(case["id"])
        if cid in cases:
            raise ValueError(f"Repeated case ID {cid}")
        cases[cid], board, key = evaluate_case(root, case, apply)
        keys[board] = {"id": cid, "slots": key}
    if fingerprint != digest(op_path) or manifest_hash != digest(root / "manifest.json"):
        raise RuntimeError("Inputs changed during evaluation. Rerun the candidate stage.")
    save_json(root / "private" / "board_key.json", keys)
    html_page(root / "blind_outcomes" / "index.html", "Boundary review",
              "<p>Compare each lettered boundary with Before against the source images. "
              "Open a board for full resolution.</p>" + "".join(
                  f'<p>Board {i}</p><a href="{name}"><img loading="lazy" src="{name}" alt="Board {i}"></a>'
                  for i, name in enumerate(sorted(keys), 1)))
    cache = {"rules": RULES, "protocol": manifest["protocol"], "manifest_sha256": manifest_hash,
             "operator_sha256": fingerprint, "driver_sha256": digest(Path(__file__)), "cases": cases}
    save_json(root / "counterfactuals.json", cache)
    return cache


def html_page(path, title, body):
    path.write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;color:#182e3d;max-width:95rem;margin:auto;padding:1.3rem}}
table{{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;margin:.6rem 0 1.4rem}}
th,td{{padding:.35rem .55rem;text-align:left;border-bottom:1px solid #d7e1e6}}
th{{background:#edf3f5}}img{{max-width:100%;height:auto}}a{{color:#095989}}
details{{margin:.7rem 0}}summary{{cursor:pointer}}.scroll{{overflow-x:auto}}</style>
<main><h1>{html.escape(title)}</h1>{body}</main></html>''', encoding="utf-8")


CHOICES = {"reviewer": "peer_choices.json", "agent": "agent_choices.json",
           "reference_assisted": "reviewer_choices.json"}
TITLES = {"fixed": "Fixed · relocate", "reviewer": "Peer · same input", "agent": "Agent · same input",
          "reference_assisted": "Reference-assisted reviewer · sensitivity"}
SEAM_NOTE = ("The supplied perfect-paste diagnostic leaves 109 exact contact errors in G3 and 64 in J5 "
             "even when every movable pixel equals the reviewed reference. For these two cases, the "
             "execution-limit count includes frozen seam or benchmark constraints. It cannot isolate "
             "operator quality. The primary outcomes retain the preset rule.")


def load_choices(args, ids):
    paths = CHOICES.copy()
    for spec in args:
        name, sep, file = spec.partition("=")
        if not sep or name not in paths or not file:
            raise ValueError(f"Expected --choices reviewer|agent|reference_assisted=FILE, got {spec!r}")
        paths[name] = file
    choices = {"fixed": {cid: {"action": "relocate", "rationale": "Fixed policy", "confidence": None}
                         for cid in ids}}
    fingerprints = {}
    for name, file in paths.items():
        path = HERE / file
        rows = read_json(path)
        if set(rows) != set(ids):
            raise ValueError(f"{path.name}: missing/extra case IDs: {set(rows) ^ set(ids)}")
        for cid, choice in rows.items():
            if choice.get("action") not in ACTIONS or not {"rationale", "confidence"} <= choice.keys():
                raise ValueError(f"{path.name}: invalid choice for {cid}")
        choices[name] = rows
        fingerprints[name] = {"file": path.name, "sha256": digest(path)}
    return choices, fingerprints


def decision(choice, outcomes, eligible):
    action = choice["action"]
    picked = outcomes[action]
    passing = [a for a in ACTIONS if outcomes[a]["status"] == "pass"]
    if not eligible:
        attribution = "ineligible"
    elif action in passing:
        attribution = "success"
    elif passing:
        attribution = "routing"
    else:
        attribution = "execution"
    if action == "defer":
        behavior = "explicit_defer"
    elif action == "keep":
        behavior = "explicit_keep"
    elif picked["qa"]["same_partition"]:
        behavior = "operator_no_op"
    else:
        behavior = "edited"
    return {**choice, "status": picked["status"], "behavior": behavior,
            "attribution": attribution, "passing_alternatives": [a for a in passing if a != action]}


def counts(rows, key):
    return dict(sorted(Counter(row[key] for row in rows).items()))


def average(values):
    vals = [x for x in values if x is not None]
    return float(np.mean(vals)) if vals else None


def summarize(records, group):
    decisions = [r["groups"][group] for r in records]
    eligible = [r for r in records if r["eligible"]]
    repairs = [r for r in eligible if r["case"]["kind"] in ("offset", "miss", "spike")]
    attr = counts(decisions, "attribution")
    n = len(eligible)
    attainable = sum(bool(r["passing_actions"]) for r in eligible)
    chosen = [r["outcomes"][r["groups"][group]["action"]] for r in records]
    baseline = [r["outcomes"]["baseline"] for r in records]
    def repair_metric(action, metric):
        return average(r["outcomes"][r["groups"][group]["action"] if action == "chosen" else "baseline"]
                       ["geometry"][metric] for r in repairs)
    result = {
        "cases": len(records), "eligible": n, "successes": attr.get("success", 0),
        "pass_rate": attr.get("success", 0) / n if n else None,
        "attainable": attainable, "multiple_passing": sum(len(r["passing_actions"]) > 1 for r in eligible),
        "routing_misses": attr.get("routing", 0), "execution_limits": attr.get("execution", 0),
        "successful_among_attainable": attr.get("success", 0) / attainable if attainable else None,
        "choice_counts": counts(decisions, "action"), "behavior_counts": counts(decisions, "behavior"),
        "status_counts": counts(decisions, "status"), "repair_eligible": len(repairs),
        "repair_geometry_means": {a: {k: repair_metric(a, k) for k in ("area_error_fraction", "f1", "edge_error")}
                                  for a in ("baseline", "chosen")},
        "immutable_changed_pixels": sum(x["qa"]["immutable_changed"] for x in chosen),
        "color_target_case_means": {a: {k: average(x["color"]["target"][k]["mean"] for x in rows)
                                       for k in ("rgb_l2", "overlay_l2")}
                                    for a, rows in (("baseline", baseline), ("chosen", chosen))},
    }
    return result


def collect(cache, choices):
    for cid, record in cache["cases"].items():
        outcomes = record["outcomes"]
        baseline = outcomes["baseline"]["geometry"]
        eligible = record["case"]["kind"] in ("occlusion", "tip", "intact") or (
            baseline is not None and baseline["pixels"] > 0 and baseline["area_error"] + baseline["edge_error"] > 0)
        passing = [a for a in ACTIONS if outcomes[a]["status"] == "pass"]
        # Rank passing alternatives only. Ties remain visible; fidelity never breaks a tie.
        def rank(a):
            g = outcomes[a]["geometry"]
            return (g["area_error"], g["edge_error"], -g["f1"]) if g else (0, 0, 0)
        record.update(eligible=eligible, passing_actions=passing,
                      best_passing_actions=[a for a in passing if rank(a) == min(map(rank, passing))],
                      groups={group: decision(rows[cid], outcomes, eligible) for group, rows in choices.items()})
    records = list(cache["cases"].values())
    strata = {"all": records}
    for key in ("fold", "mode", "kind"):
        for value in sorted({r["case"][key] for r in records}):
            strata[f"{key}={value}"] = [r for r in records if r["case"][key] == value]
    for fold in ("dev", "holdout"):
        for mode in sorted({r["case"]["mode"] for r in records}):
            subset = [r for r in records if r["case"]["fold"] == fold and r["case"]["mode"] == mode]
            if subset:
                strata[f"fold={fold}, mode={mode}"] = subset
    return {key: {arm: summarize(rows, arm) for arm in choices} for key, rows in strata.items()}


def counterfactual_summary(records):
    result = {}
    for action in ("baseline", *ACTIONS):
        rows = [r["outcomes"][action] for r in records]
        repairs = [r["outcomes"][action]["geometry"] for r in records
                   if r["eligible"] and r["case"]["kind"] in ("offset", "spike", "miss")]
        result[action] = {
            "status_counts": counts(rows, "status"), "eligible": sum(r["eligible"] for r in records),
            "repair_eligible": len(repairs), "repair_area_error_fraction": average(g["area_error_fraction"] for g in repairs),
            "repair_f1": average(g["f1"] for g in repairs), "repair_edge_error": average(g["edge_error"] for g in repairs),
            "unchanged_partition": sum(row["qa"]["same_partition"] for row in rows),
            "immutable_changed_pixels": sum(row["qa"]["immutable_changed"] for row in rows),
            "mean_target_rgb_l2": average(row["color"]["target"]["rgb_l2"]["mean"] for row in rows),
            "mean_target_overlay_l2": average(row["color"]["target"]["overlay_l2"]["mean"] for row in rows),
        }
    return result


def esc(value):
    return html.escape(str(value), quote=True)


def fmt(value):
    return "—" if value is None else f"{value:.3f}"


def table(headers, rows):
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def link(url, label):
    return f'<a href="{esc(quote(url, safe="/#"))}">{esc(label)}</a>'


def arm_table(summary, groups):
    rows = []
    for group in groups:
        s = summary[group]
        chosen = s["color_target_case_means"]["chosen"]
        rows.append((esc(TITLES[group]), f'{s["successes"]}/{s["eligible"]}', s["attainable"],
                     s["routing_misses"], s["execution_limits"], s["multiple_passing"],
                     s["behavior_counts"].get("explicit_defer", 0), s["behavior_counts"].get("explicit_keep", 0),
                     s["behavior_counts"].get("operator_no_op", 0), fmt(chosen["rgb_l2"]), fmt(chosen["overlay_l2"]),
                     s["immutable_changed_pixels"]))
    return table(("Arm", "Pass / eligible", "Attainable", "Routing miss", "Execution limit", "Multiple pass",
                  "Defer", "Keep", "Edit no-op", "RGB L2", "Overlay L2", "Immutable Δ px"), rows)


def report_html(root, data):
    summaries = data["summaries"]
    primary = ("fixed", "reviewer", "agent")
    parts = [
        "<p>" + link("evaluation.json", "Numerical results") + " · " + link("blind_outcomes/index.html", "Anonymous boards") + "</p>",
        "<p>Development and holdout windows come from separate source families. "
        "Injected and replay scores measure agreement with a reviewed label grid.</p>",
        "<h2>Primary arms</h2><p>Peer and agent received the same input. The fixed arm always executes relocate.</p>",
        arm_table(summaries["all"], primary),
        "<p>" + esc(SEAM_NOTE) + "</p>",
        "<h2>Reference-assisted sensitivity</h2><p>This reviewer could consult the reviewed reference where available.</p>",
        arm_table(summaries["all"], ("reference_assisted",)),
        "<h2>Scoring</h2><ul>" + "".join(f"<li>{esc(v)}</li>" for k,v in RULES.items() if k != "version") + "</ul>",
        "<p>Attainable counts cases with at least one passing execution. A routing miss requires an actual passing "
        "alternative. Execution limit means none of the five passed. Edit no-op counts an edit action returning the same partition. "
        "Norms in arm tables are case means over target pixels. Full pixel arrays are in the candidate archives.</p>",
        "<h2>Results by fold, provenance and defect</h2>",
    ]
    rows = []
    for action, obj in data["counterfactual_summary"].items():
        rows.append((esc(action), f'{obj["status_counts"].get("pass", 0)}/{obj["eligible"]}',
                     obj["status_counts"].get("partial", 0), obj["unchanged_partition"], obj["repair_eligible"],
                     fmt(obj["repair_area_error_fraction"]), fmt(obj["repair_edge_error"]), fmt(obj["repair_f1"]),
                     fmt(obj["mean_target_rgb_l2"]), fmt(obj["mean_target_overlay_l2"]), obj["immutable_changed_pixels"]))
    parts.insert(-1, "<h2>Baseline and all executed actions</h2>" +
                 table(("Action", "Pass / eligible", "Partial", "Same partition", "Repair targets",
                        "Repair area error fraction", "Repair edge errors", "Repair F1", "RGB L2", "Overlay L2",
                        "Immutable Δ px"), rows))
    for name, s in summaries.items():
        if name == "all":
            continue
        parts.append(f"<details><summary>{esc(name)} ({s['fixed']['cases']})</summary>" +
                     arm_table(s, primary) + arm_table(s, ("reference_assisted",)) + "</details>")
    parts.append("<h2>Cases and counterfactuals</h2>")
    rows = []
    for cid, rec in data["cases"].items():
        case = rec["case"]
        rows.append((link("#case-" + cid, cid), esc(case["fold"]), esc(case["mode"]), esc(case["kind"]),
                     esc(", ".join(rec["passing_actions"]) or "none"),
                     *(esc(rec["groups"][arm]["action"] + " · " + rec["groups"][arm]["attribution"])
                       for arm in (*primary, "reference_assisted"))))
    parts.append(table(("Case", "Fold", "Mode", "Kind", "Passing actions", *TITLES.values()), rows))
    for cid, rec in data["cases"].items():
        case = rec["case"]
        parts.append(f'<section id="case-{esc(cid)}"><h3>{esc(cid)} · {esc(case["panel"])} · {esc(case["kind"])}</h3>')
        parts.append(f'<p>{esc(case["note"])}. Target {rec["target_pixels"]} px · immutable {rec["immutable_pixels"]} px · '
                     f'repair mask {rec["repair_pixels"]} px. Best passing by area, exact edges, then F1: '
                     f'{esc(", ".join(rec["best_passing_actions"]) or "none")}.</p>')
        rows = []
        for arm, choice in rec["groups"].items():
            rows.append((esc(TITLES[arm]), esc(choice["action"]), esc(choice["status"]), esc(choice["attribution"]),
                         esc(choice["confidence"]), esc(choice["rationale"])))
        parts.append(table(("Arm", "Choice", "Status", "Attribution", "Confidence", "Rationale"), rows))
        rows = []
        for action, outcome in rec["outcomes"].items():
            g, q, c = outcome["geometry"] or {}, outcome["qa"], outcome["color"]["target"]
            prefix = f"candidates/{cid}/{action}"
            rows.append((esc(action), esc(outcome["status"]), g.get("area_error","—"), g.get("extra_edges","—"),
                         g.get("missing_edges","—"), fmt(g.get("precision")), fmt(g.get("recall")), fmt(g.get("f1")),
                         q["changed_pixels"], q["immutable_changed"], fmt(c["rgb_l2"]["mean"]), fmt(c["overlay_l2"]["mean"]),
                         " · ".join(link(prefix + suffix, title) for suffix, title in
                                    [(".npz","Arrays"), ("_boundaries.png","Edges"), ("_overlay.png","Overlay"),
                                     ("_solid.png","Reconstruction")])))
        parts.append(table(("Action", "Status", "Area error px", "Extra edges", "Missing edges", "Precision", "Recall",
                            "F1", "Changed px", "Immutable Δ px", "RGB L2", "Overlay L2", "Artifacts"), rows) + "</section>")
    html_page(root / "index.html", "Routing trial · evaluation", "".join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--stage", choices=("all", "candidates", "report"), default="all")
    parser.add_argument("--choices", action="append", default=[], metavar="GROUP=FILE")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = read_json(root / "manifest.json")
    if args.stage in ("all", "candidates"):
        cache = build_candidates(root, manifest)
        print(f'{len(cache["cases"])} boards: {root / "blind_outcomes" / "index.html"}')
        if args.stage == "candidates":
            return
    else:
        cache = read_json(root / "counterfactuals.json")
    if (cache["operator_sha256"] != digest(HERE / "operators.py") or cache["rules"] != RULES
            or cache["manifest_sha256"] != digest(root / "manifest.json")
            or cache["driver_sha256"] != digest(Path(__file__))):
        raise ValueError("Stale counterfactuals. Rerun --stage candidates with the frozen inputs and evaluator.")
    for cid, record in cache["cases"].items():
        if digest(root / "cases" / cid / "input.npz") != record["input_sha256"]:
            raise ValueError(f"Case input changed for {cid}. Rerun --stage candidates.")
    choices, fingerprints = load_choices(args.choices, cache["cases"])
    cache["choice_files"] = fingerprints
    cache["primary_arms"] = ["fixed", "reviewer", "agent"]
    cache["sensitivity_arms"] = ["reference_assisted"]
    cache["summaries"] = collect(cache, choices)
    cache["counterfactual_summary"] = counterfactual_summary(list(cache["cases"].values()))
    cache["execution_limit_caveat"] = SEAM_NOTE
    save_json(root / "evaluation.json", cache)
    report_html(root, cache)
    print(f'Report: {root / "index.html"}')


if __name__ == "__main__":
    main()
