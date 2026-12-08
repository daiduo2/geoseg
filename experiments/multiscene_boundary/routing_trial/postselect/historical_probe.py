"""Replay the v4 geometric nominations. Run with python -B historical_probe.py."""

import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


BASE = Path(__file__).resolve().parents[2]
ROOT = BASE.parents[1]
V1 = BASE / "runs/routing_trial/v1"
OUT = V1.parent / "postselect_01"
DET = ROOT / "experiments/anchor_confidence_20261119_sop/singularity_screen_01/detector"
ACTIONS = ("keep", "despike", "relocate")
CASES = ("D2", "R6")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def detect(labels, offset, detector, rules):
    graph = detector["build_crack_boundary_graph"](labels)
    assert not graph.validate()
    interior = sum(len(s.crack_ids) for s in graph.segments if s.kind == "interface")
    assert interior == (np.diff(labels, axis=1) != 0).sum() + (np.diff(labels, axis=0) != 0).sum()
    groups, unstable = detector["propose"](graph, rules)

    def record(member):
        return dict(type=member["types"][0], xy=(np.array(member["xy"], int) + offset).tolist(),
                    pairs=[list(graph.segments[i].labels_pair) for i in member["segments"]
                           if graph.segments[i].kind == "interface"], angles=member["scales"])

    members = []
    for group in groups:
        for member in group["members"]:
            members.append(dict(**record(member), group=group["id"],
                                group_xy=(np.asarray(group["xy"], int) + offset).tolist()))
    return graph, members, [record(m) for m in unstable]


def in_box(xy, box):
    return box[0] <= xy[0] <= box[2] and box[1] <= xy[1] <= box[3]


def target_segment(case, seg):
    return seg.kind == "interface" and (
        8 in seg.labels_pair if case == "D2" else seg.labels_pair == (5, 7)
    )


def horizontal_crossing(labels, origin, column, pair):
    column = int(column)
    x = column - origin[0]
    ys = [y for y in range(1, len(labels)) if set(labels[y-1:y+1, x]) == set(pair)]
    assert len(ys) == 1
    y = int(ys[0] + origin[1])
    return [[column, y], [column + 1, y]]


def focus(case, labels, origin, members, site):
    if case == "R6":
        # v1 applies its maximum displacement to this one pixel column. Both grid
        # ends of the crossing are exact. A flat relocated crossing has no apex.
        column = (site[0] + site[2]) // 2
        points = horizontal_crossing(labels, origin, column, (5, 7))
        return dict(center_column_crossing=points, exact_corner_xy=[
            m["xy"] for m in members if m["type"] == "persistent_corner" and m["xy"] in points
        ])
    y, x = np.where(labels == 8)
    last = x.max()
    rows = y[x == last] + origin[1]
    end_x = int(last + origin[0] + 1)
    right = [[end_x, int(r)] for r in sorted(set(rows) | set(rows+1))]
    return dict(rightmost_label8_cell_column=end_x-1, right_face_grid_vertices=right,
                junctions_on_right_face=[m["xy"] for m in members
                    if m["type"] == "multi_material_junction" and m["xy"] in right],
                exact_corner_xy=[m["xy"] for m in members
                    if m["type"] == "persistent_corner" and m["xy"] in right])


def raster(case, graph, box, original, repair, cfg):
    """Original RGB support at unit crack midpoints, retaining only unmasked disks."""
    radius = cfg["support_distance_px"]
    dark = original.max(axis=2) <= cfg["dark_max_rgb"]
    h, w = dark.shape
    out = []
    for seg in graph.segments:
        if not target_segment(case, seg):
            continue
        edges = []
        for cid in seg.crack_ids:
            edge = graph.cracks[cid]
            a, b = (graph.vertices[i] for i in (edge.v0, edge.v1))
            edges.append(((a.x+b.x)/2, (a.y+b.y)/2))
        if not any(in_box(p, box) for p in edges):
            continue
        scopes = {"edit_box": box, "full_connected_path": None}
        if case == "R6":
            mid = (box[0]+box[2])//2
            scopes["injected_columns"] = [mid-2, box[1], mid+3, box[3]]
        stats = {key: [0, 0, 0] for key in scopes}
        for x, y in edges:
            # Include every source cell center within the closed support disk.
            ix = np.arange(int(np.ceil(x-radius-.5)), int(np.floor(x+radius-.5))+1)
            iy = np.arange(int(np.ceil(y-radius-.5)), int(np.floor(y+radius-.5))+1)
            yy, xx = np.where((ix[None, :]+.5-x)**2 + (iy[:, None]+.5-y)**2 <= radius**2)
            xx, yy = ix[xx], iy[yy]
            valid = (xx.min() >= 0 and yy.min() >= 0 and xx.max() < w and yy.max() < h
                     and not repair[yy, xx].any())
            supported = valid and dark[yy, xx].any()
            for key, bounds in scopes.items():
                if bounds is None or in_box((x, y), bounds):
                    stats[key][0] += 1
                    stats[key][1] += int(valid)
                    stats[key][2] += int(supported)
        out.append(dict(pair=list(seg.labels_pair), full_graph_segment=seg.id, scopes={
            key: dict(total_edges=t, eligible_edges=v, dark_supported_edges=s,
                      fraction=s/v if v else None) for key, (t, v, s) in stats.items()}))
    return out


def board(tiles):
    scale, width, height = 6, 532, 425
    im = Image.new("RGB", (3*width, 76+2*height), "white")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=17)
    draw.text((12, 7), "Historical nominations on original RGB   |   panel grid coordinates", fill="black", font=font)
    draw.text((12, 35), "Cyan: label interface    Orange circle: persistent corner    Violet square: junction    Grey box: editable area", fill="black", font=font)
    for index, (case, action, rgb, graph, members, offset, box) in enumerate(tiles):
        left, top = index%3*width+12, index//3*height+76
        draw.text((left, top), f"{case}   {action}     crop origin {tuple(map(int,offset))}", font=font, fill="black")
        top += 26
        im.paste(Image.fromarray(rgb).resize((rgb.shape[1]*scale, rgb.shape[0]*scale), Image.Resampling.NEAREST), (left,top))

        def pos(x, y):
            return (left+x*scale, top+y*scale)

        draw.rectangle([pos(*(box[:2]-offset)), pos(*(box[2:]-offset))], outline="gray", width=2)
        for s in graph.segments:
            if s.kind == "interface":
                for cid in s.crack_ids:
                    e = graph.cracks[cid]
                    draw.line([pos(graph.vertices[v].x, graph.vertices[v].y) for v in (e.v0,e.v1)], fill="#00c8d7")
        for m in members:
            x,y = pos(*(m["xy"]-offset))
            bounds = (x-5,y-5,x+5,y+5)
            if m["type"] == "persistent_corner":
                draw.ellipse(bounds, outline="#ff7710", width=3)
            if m["type"] == "multi_material_junction":
                draw.rectangle(bounds, outline="#a231e5", width=3)
    im.save(OUT / "historical_probe.png")


def main():
    detector = runpy.run_path(str(DET / "run_detector.py"))
    rules = read(DET / "detector_rules.json")
    data = {c["id"]: c for c in read(V1 / "manifest.json")["cases"]}
    result = dict(
        implementation="singularity_screen_01/detector/run_detector.py:propose; original crack graph and unchanged rules",
        slide_provenance="deliverables/geoseg_group_meeting_v4_20261120/build_content_gate.py, E02 (rules) and E03",
        geometry=rules["geometry"], coordinates="All reported xy are panel grid corners, including crop members. "
        "Pixel [row,col] has center (col+0.5,row+0.5). Subtract 0.5 on each axis for pixel-center coordinates.",
        matching="Exact raw member coordinates only; merged group centers, unstable peaks and nearby corners do not count.",
        scopes="Primary detector runs on v1 context crops. Full panel is a post-freeze validation splice into vetted v6. "
        "Full-panel output lists members only within the closed edit box; IDs are local to each graph.",
        raster_definition="Diagnostic only. Count unit crack midpoints with any original JPEG pixel max(R,G,B)<=100 "
        "within 2.5 px. Exclude whole disks intersecting masked cells or extending to off-image cell centers. "
        "Denominator is eligible edges. A dark stroke may be unrelated; no signed contrast or color-side persistence is claimed. "
        "Historical distance and darkness thresholds; midpoint sampling and mask exclusion are probe-specific.",
        validation="v6 is the construction reference, not independent ground truth. R6 center column comes from the "
        "v1 injection formula. A corner nomination cannot distinguish a real corner from a deformation.",
        hashes={}, cases={})

    def track(path):
        result["hashes"][path.relative_to(ROOT).as_posix()] = sha(path)
        return path

    for path in (DET/"run_detector.py", DET/"detector_rules.json",
                 ROOT/"src/geoseg/modules/curve_editor/crack_boundary.py", V1/"manifest.json"):
        track(path)
    frozen = {}
    for case in CASES:
        meta = data[case]
        offset = np.array(meta["context_bbox"][:2])
        with np.load(track(V1/"cases"/case/"input.npz")) as inp:
            prior, editable, mask = (inp[k] for k in ("labels", "editable", "repair"))
        for action in ACTIONS:
            with np.load(track(V1/"candidates"/case/(action+".npz"))) as npz:
                labels = npz["labels"]
            assert np.array_equal(labels[~editable | mask], prior[~editable | mask])
            if action == "keep":
                assert np.array_equal(labels, prior)
            frozen[case, action] = (labels, *detect(labels, offset, detector, rules))

    # Reference data first enter here, after all six primary detections.
    tiles = []
    for case in CASES:
        meta = data[case]
        box = np.array(meta["bbox"])
        x,y,r,b = meta["context_bbox"]
        offset = np.array([x,y])
        crop = np.s_[y:b,x:r]
        lineage = read(track(ROOT/meta["lineage"]))
        ref_path = track(ROOT/lineage["labels"])
        jpg = track(ROOT/"validation/curated/images/paper22_fig5a.jpg")
        mask_path = track(ROOT/"experiments/local_boundary_evidence/preprocessed_input/repair_mask.png")
        assert sha(jpg) == lineage["hashes"][jpg.relative_to(ROOT).as_posix()]
        assert sha(ref_path) == meta["ref_sha256"] and sha(mask_path) == meta["mask_sha256"]
        with np.load(ref_path) as npz:
            ref = npz["labels"]
        original = np.asarray(Image.open(jpg).convert("RGB"))
        mask = np.asarray(Image.open(mask_path).convert("L")) > 0
        assert original.shape[:2] == mask.shape == ref.shape
        with np.load(V1/"cases"/case/"input.npz") as inp:
            assert np.array_equal(ref[crop], inp["reference"]) and np.array_equal(mask[crop], inp["repair"])
            assert np.array_equal(inp["labels"][~inp["editable"]], ref[crop][~inp["editable"]])
        case_result = dict(crop_xyxy=meta["context_bbox"], edit_xyxy=meta["bbox"], candidates={})
        result["cases"][case] = case_result
        if case == "R6":
            case_result["v6_center_crossing"] = horizontal_crossing(ref, (0,0), (box[0]+box[2])//2, (5,7))
        else:
            case_result["v6_label8_right_face"] = focus(case, ref[crop], offset, [], box)["right_face_grid_vertices"]
        for action in ACTIONS:
            labels, graph, members, unstable = frozen[case,action]
            full = ref.copy()
            full[crop] = labels
            fg, fm, fu = detect(full, (0,0), detector, rules)
            # Component and group numbering can change when context grows.
            def interior_signature(records):
                return sorted((m["type"], m["xy"], sorted(m["pairs"])) for m in records if in_box(m["xy"], box))

            candidate = dict(focus=focus(case, labels, offset, members, box),
                             v6_different_cells_in_edit=int(np.count_nonzero(labels != ref[crop])),
                             crop_full_edit_members_match=interior_signature(members) == interior_signature(fm),
                             crop_members=members, crop_unstable=unstable,
                             full_members_in_edit=[m for m in fm if in_box(m["xy"], box)],
                             full_unstable_in_edit=[m for m in fu if in_box(m["xy"], box)],
                             full_path_raster=raster(case, fg, box, original, mask, rules["evidence_diagnostics"]))
            case_result["candidates"][action] = candidate
            tiles.append((case,action,original[crop],graph,members,offset,box))
    OUT.mkdir(parents=True, exist_ok=True)
    board(tiles)
    (OUT/"historical_probe.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
