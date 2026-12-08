"""Rebuild the ph01 face assignments and repair two visually reviewed contacts."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from geoseg.modules.curve_editor.crack_boundary import build_crack_boundary_graph

HERE = Path(__file__).resolve().parent
SUITE = HERE.parent
SOURCE = SUITE / "runs/denoised_03/inputs/ph01_page8_panel3"
BEFORE = SUITE / "runs/ph01_corner_pass_01"
OUT = SUITE / "runs/ph01_face_repair_01"
sys.path.insert(0, str(SUITE.parent / "svg_vectorization"))
from run_vector_first import face_raster  # noqa: E402

sys.path.insert(0, str(SUITE / "ph01_replay"))
from residual import heat  # noqa: E402


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counts(values):
    keys, frequencies = np.unique(values, return_counts=True)
    return {int(k): int(n) for k, n in zip(keys, frequencies)}


def box(mask):
    ys, xs = np.where(mask)
    if xs.size:
        return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def nearest_valid(grid, invalid):
    indices = ndi.distance_transform_edt(invalid, return_indices=True, return_distances=False)
    return grid[tuple(indices)]


def replay(rgb, exact):
    historical = read(SOURCE / "face_assignment.json")
    owners, fills = face_raster((SOURCE / "trace.svg").read_text())
    holes = int(np.count_nonzero(owners == 0))
    owners = nearest_valid(owners, owners == 0)
    x0, y0, _, _ = read(SOURCE / "lineage.json")["crop_xyxy"]
    samples = np.array([rgb[y-y0, x-x0] for x, y in historical["sample_xy_original"]])
    np.testing.assert_array_equal(samples, historical["sample_rgb"])
    colors = np.array([list(bytes.fromhex(f[1:])) for f in fills], dtype=float)
    face_class = np.linalg.norm(colors[:, None] - samples, axis=2).argmin(1) + 1
    np.testing.assert_array_equal(face_class, historical["face_labels"])
    raw = face_class[owners-1]
    median = ndi.median_filter(raw, size=3)
    lower = median.copy()
    region = lower[255-y0:]
    region[:] = nearest_valid(region, ~np.isin(region, [9, 10, 11]))
    fragments = np.zeros_like(exact, dtype=bool)
    for value in np.unique(lower):
        cc, _ = ndi.label(lower == value)
        fragments |= (cc > 0) & (np.bincount(cc.ravel())[cc] < 20)
    np.testing.assert_array_equal(nearest_valid(lower, fragments), exact)
    return owners, fills, face_class, samples, holes, [raw, median, lower, exact]


def crossing(column, center, radius, above, below):
    """Place one reviewed contact at the best two-colour split in a narrow scan."""
    lo = max(0, int(round(center)) - radius)
    hi = min(len(column), int(round(center)) + radius)
    pixels = column[lo:hi].astype(float)
    cost_a = np.sum((pixels - above) ** 2, axis=1)
    cost_b = np.sum((pixels - below) ** 2, axis=1)
    return lo + int(np.argmin(np.r_[0, np.cumsum(cost_a - cost_b)]))


def repair_crown(exact, rgb, samples):
    # The lower brown arch runs directly below the single continuous cyan band.
    # Guide points locate its underside, including the birth of the olive wedge.
    # They constrain the search through nearby parallel contacts at the crown.
    guides = [(0,70),(12,70),(20,68),(28,62),(40,50),(50,41),(60,36),
              (72,29),(80,25),(90,22),(104,19),(118,16),(136,14),(149,14),
              (158,16),(163,19),(167,24),(169,29),(171,32),(175,38),
              (180,42),(190,50),(204,56),(215,61),(228,63)]
    gx, gy = np.array(guides).T
    cyan, _ = ndi.label(exact == 4)
    cyan_id = cyan[36, 7]
    result = exact.copy()
    limits = []
    for x in range(exact.shape[1]):
        top = crossing(rgb[:, x], np.where(cyan[:, x] == cyan_id)[0][-1]+1, 3,
                       samples[3], samples[2])
        # Adjacent material traced below the band on the source panel. Changes
        # of substrate at the two locked triple points respect their old sides.
        if x < 106:
            substrate = 5
        elif x < 142:
            substrate = 6
        elif x < 168:
            substrate = 7
        elif x < 169:
            substrate = 5
        else:
            substrate = 10
        guide = np.interp(x, gx, gy)
        bottom = crossing(rgb[:, x], guide, 4, samples[2], samples[substrate-1])
        if x in (105,106):
            bottom = 19
        if x in (141,142):
            bottom = 14
        assert 0 <= top < bottom
        # Only the attached transition, not the other brown band above the cyan.
        old_top = np.where(cyan[:, x] == cyan_id)[0][-1] + 1
        upper = result[max(0, old_top-3):top, x]
        upper[np.isin(upper, [3, 10])] = 4
        result[top:bottom, x] = 3
        tail = result[bottom:int(round(guide))+12, x]
        if substrate == 10:
            # Greenish edge of the olive / blue contact is below this repair.
            tail[tail == 3] = 10
            if x <= 182:
                # The observable olive taper broadens into face 159 at right.
                end = np.interp(x, [169,170,171,174,180,182], [31,36,39,44,51,54])
                foot = crossing(rgb[:, x], end, 4, samples[9], samples[4])
                assert foot > bottom
                result[bottom:foot, x] = 10
                edge = result[foot:int(end)+7, x]
                edge[np.isin(edge, [4,10])] = 5
        else:
            wrong = np.isin(tail, [3,4,10])
            if substrate == 6:
                wrong |= tail == 5
            tail[wrong] = substrate
        limits.append((int(top), int(bottom)))
    return result, np.array(limits)


def repair_lower(exact, rgb, samples):
    # The three left-hand rust components intersect the same olive/orange
    # contact. Follow each component to its end, including the orange frame.
    cc, _ = ndi.label(exact == 9)
    seeds = [(0,315), (18,302), (48,294)]
    ids = [cc[y,x] for x,y in seeds]
    assert 0 not in ids and len(set(ids)) == len(seeds)
    pocket = np.isin(cc, ids)
    support = ndi.binary_dilation(pocket, iterations=2)
    for x in range(box(pocket)[2]):
        last_olive = np.where(exact[255:, x] == 10)[0][-1] + 255
        support[last_olive-4:last_olive+6, x] = True
    assert np.all(np.isin(exact[support], [9,10,11]))
    local = rgb[support].astype(float)
    # Pixel-wise choice permits the lower contact to double back on itself.
    result = exact.copy()
    result[support] = 10 + np.linalg.norm(local[:,None]-samples[[9,10]], axis=2).argmin(1)
    return result, support, pocket

def repair_wings(result, owners, rgb, samples):
    # Each set names a reviewed set of SVG fills and the two materials on
    # its opposite sides. Include median/fragment spill by whole component.
    plan = [(10, [5,43,33], (1,2)), (10, [20,61,84], (2,3)),
            (10, [90,105,108], (3,4)), (2, [68], (3,4))]
    for wrong, face_ids, pair in plan:
        cc, _ = ndi.label(result == wrong)
        ids = np.unique(cc[np.isin(owners, face_ids) & (result == wrong)])
        mask = np.isin(cc, ids)
        assert len(ids) and 0 not in ids and box(mask)[3] < 40
        neighbors = np.unique(result[ndi.binary_dilation(mask) & ~mask])
        np.testing.assert_array_equal(neighbors, pair)
        options = np.array(pair)
        result[mask] = options[np.linalg.norm(
            rgb[mask, None].astype(float)-samples[options-1], axis=2).argmin(1)]

def load_locks(exact):
    graph = build_crack_boundary_graph(exact)
    pins = {}
    for p in read(SUITE / "ph01_replay/edits.json")["patches"]:
        pins[p["interface"]] = p["anchors"]
    for p in read(SUITE / "ph01_replay/corner_locks.json")["patches"]:
        pins.setdefault(p["segment"], []).extend(p["anchors"])
    assert sum(map(len, pins.values())) == 10
    frozen = np.zeros_like(exact, dtype=bool)
    locked = []
    with np.load(BEFORE / "curves.npz") as curves:
        for sid, anchors in sorted(pins.items()):
            seg = graph.segments[sid]
            vertices = seg.vertices.astype(int)
            np.testing.assert_array_equal(vertices, curves[f"exact_{sid}"])
            for pin in anchors:
                assert np.any(np.all(vertices == pin, axis=1))
                assert np.any(np.all(curves[f"smooth_{sid}"] == pin, axis=1))
            # The two incident pixels of every unit crack, including end edges.
            for a, b in zip(vertices[:-1], vertices[1:]):
                x, y = np.minimum(a, b)
                if a[0] == b[0]:
                    frozen[y, x-1:x+1] = True
                else:
                    frozen[y-1:y+1, x] = True
            locked.append((seg, anchors))
    return frozen, locked


def check_graph(labels, locked):
    graph = build_crack_boundary_graph(labels)
    assert not graph.validate()
    audit = []
    for seg, anchors in locked:
        matches = [s for s in graph.segments_for_pair(*seg.labels_pair)
                   if np.array_equal(s.vertices, seg.vertices) or
                   np.array_equal(s.vertices[::-1], seg.vertices)]
        assert len(matches) == 1, seg.id
        audit.append(dict(old_branch=seg.id, new_branch=matches[0].id, pair=seg.labels_pair,
                          identical_ordered_vertices=len(seg.vertices),
                          reversed_order=bool(np.array_equal(matches[0].vertices[::-1], seg.vertices)),
                          anchors_xy=anchors))
    return graph, audit


def validate(exact, result, limits, graph):
    x = np.arange(result.shape[1])
    top, bottom = limits.T
    y = np.arange(result.shape[0])[:, None]
    band = (y >= top) & (y < bottom)
    cc, _ = ndi.label(result == 3)
    # The entire connected material component equals the reviewed column runs.
    np.testing.assert_array_equal(cc == cc[50,7], band)
    assert np.all(result[top-1, x] == 4)
    assert np.all(result[bottom, x] != 3)
    old_cc, _ = ndi.label(exact == 3)
    old_parts = np.unique(old_cc[band])
    olive, n_olive = ndi.label((result == 10) & (y < 100))
    assert n_olive == 1 and olive[76,225] == 1
    for color, expected in [(1,2),(2,2),(3,3),(4,1),(5,2)]:
        assert ndi.label(result == color)[1] == expected
    # Independent of the edit mask: exclude only the true upper rust component.
    def lower_check(grid):
        rust, _ = ndi.label(grid == 9)
        true_rust = rust[251,7]
        assert true_rust
        lower = np.s_[255:, :115]
        unexpected = (rust[lower] != true_rust) & ~np.isin(grid[lower], [10,11])
        return int(unexpected.sum())
    assert lower_check(result) == 0
    contact = [s for s in graph.segments_for_pair(10,11) if s.vertices[:,0].min() < 115]
    assert len(contact) == 1 and not contact[0].branched and not contact[0].closed
    path = contact[0].vertices
    assert path[:,0].min() == 0 and path[:,0].max() >= 115
    tip = [np.flatnonzero(result[row,:40] == 10).tolist() for row in range(298,303)]
    assert [xs[0] if xs else None for xs in tip] == [17,17,16,15,None]
    return dict(
        crown=dict(old_brown_components_intersecting_band=int(np.count_nonzero(old_parts)),
                   new_brown_components=1, columns_with_one_unbroken_class3_run=len(x),
                   above_class4_all_columns=True, span_xyxy=box(band),
                   top_olive_components=1, real_olive_xyxy=box(olive == 1)),
        lower=dict(x_inclusive=[0,114], extraneous_pixels_below_true_rust_before=lower_check(exact),
                   extraneous_pixels_below_true_rust_after=0, direct_10_11_branch=contact[0].id,
                   endpoints_xy=path[[0,-1]].astype(int).tolist(), branched=False,
                   olive_run_x_inclusive_for_y298_through302=[
                       [xs[0],xs[-1]] if xs else [] for xs in tip],
                   tip_note="At y=301 olive returns left to x=15. At y=298 its left edge was x=17. Orange is visible directly beneath at y=302."))


def face_table(owners, fills, assigned, stages, result):
    exact = stages[-1]
    records = []
    for i, fill in enumerate(fills, 1):
        mask = owners == i
        changed = mask & (exact != result)
        entry = dict(id=i, fill=fill, bbox=box(mask), pixels=int(mask.sum()),
                     fill_class=int(assigned[i-1]), median=counts(stages[1][mask]),
                     lower_filter=counts(stages[2][mask]), exact=counts(exact[mask]),
                     repaired=counts(result[mask]), changed=int(changed.sum()))
        if changed.any():
            pairs, n = np.unique(np.column_stack([exact[changed],result[changed]]),
                                 axis=0, return_counts=True)
            entry["changes_old_new_count"] = np.column_stack([pairs,n]).tolist()
            entry["action"] = ("split by visible material contact"
                               if len(entry["repaired"]) > 1 else "one material throughout")
        records.append(entry)
    return records


def owner_board(rgb, owners, samples, exact, result):
    boxes = [(0,0,229,85), (0,270,115,332)]
    scales = [3,4]
    names = ["Whole upper arch", "Left olive / orange contact"]
    rng = np.random.default_rng(43)
    palette = rng.integers(75,218,(int(owners.max())+1,3),dtype=np.uint8)
    boards = [rgb, palette[owners], samples[exact-1], samples[result-1]]
    legends = ["Denoised", "SVG path IDs", "Old exact", "Repaired exact"]
    tile_widths = [(b[2]-b[0])*scale for b,scale in zip(boxes,scales)]
    sheet = Image.new("RGB", (sum(tile_widths)+24,4*288), "white")
    pen = ImageDraw.Draw(sheet)
    for row, (grid,title) in enumerate(zip(boards,legends)):
        left = 4
        for k,(bounds,scale) in enumerate(zip(boxes,scales)):
            x,y,right,bot = bounds
            header = row*288
            pen.text((left,header+3), f"{names[k]}   |   {title}", fill="#172f3b",font_size=16)
            tile = Image.fromarray(grid).crop(bounds)
            sheet.paste(tile.resize((tile.width*scale,tile.height*scale), Image.Resampling.NEAREST),
                        (left,header+26))
            if row == 1:
                face_ids = ([5,84,129,157,77,48,26,60,20,90,135,159]
                            if k == 0 else [314,315,335,343,352,354])
                for i in face_ids:
                    yy,xx = np.where(owners[y:bot,x:right] == i)
                    idx = np.argmin((xx-np.median(xx))**2+(yy-np.median(yy))**2)
                    px = np.clip(xx[idx]*scale,13,tile.width*scale-13)
                    py = np.clip(yy[idx]*scale,7,tile.height*scale-8)
                    pen.text((left+px,header+26+py),str(i),fill="white",anchor="mm",
                             stroke_width=2,stroke_fill="#172f3b",font_size=13)
            left += tile_widths[k]+12
    sheet.save(OUT / "face_owners.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(BEFORE / "pixels.npz") as prior:
        Image.fromarray(heat(prior["residual_rgb_l2"])).save(OUT / "before_heat.png")
    rgb = np.array(Image.open(SOURCE / "denoised.png").convert("RGB"))
    with np.load(SOURCE / "labels.npz") as data:
        exact = data["labels"]
    owners, fills, assigned, samples, holes, stages = replay(rgb, exact)
    frozen, locked = load_locks(exact)
    upper, limits = repair_crown(exact, rgb, samples)
    repair_wings(upper, owners, rgb, samples)
    np.testing.assert_array_equal(upper[frozen], exact[frozen])
    lower, support, pocket = repair_lower(exact, rgb, samples)
    np.testing.assert_array_equal(lower[frozen], exact[frozen])
    assert np.all(upper[support] == exact[support])
    result = upper.copy()
    result[support] = lower[support]
    np.testing.assert_array_equal(result[frozen], exact[frozen])
    graph, locks = check_graph(result, locked)
    checks = validate(exact, result, limits, graph)
    assert np.all(result[owners == 159] == 10)
    changes = exact != result
    repair_mask = np.array(Image.open(SOURCE / "repair_mask.png")) != 0
    assert not changes[repair_mask].any()
    output_labels = OUT / "face_labels.npz"
    np.savez_compressed(output_labels, labels=result)
    with np.load(output_labels) as saved:
        assert saved.files == ["labels"]
        np.testing.assert_array_equal(saved["labels"], result)
    owner_board(rgb, owners, samples, exact, result)
    files = [SOURCE / n for n in ("denoised.png","labels.npz","trace.svg","face_assignment.json")]
    files += [HERE / "roi_review.json", BEFORE / "curves.npz", OUT / "before_heat.png", output_labels]
    report = dict(
        coordinates="Cropped panel pixels, xyxy half-open. SVG path IDs start at 1; curve IDs are independent.",
        files_sha256={p.relative_to(SUITE).as_posix():sha(p) for p in files},
        replay=dict(stages=["nearest RGB exemplar to fill", "numeric 3x3 median",
                            "from row 255 replace all except 9/10/11 by nearest allowed",
                            "nearest survivor for 4-connected fragments smaller than 20 pixels"],
                    original_unowned_pixels_filled_by_edt=holes, exact_mismatches=0,
                    stage_changes=[int(np.sum(a!=b)) for a,b in zip(stages,stages[1:])]),
        findings=[
            "Across the lower dark-brown arch the same class 3 is visible below cyan 4. Vertical print tint at x~118 and 149 crosses the strata. Fills 48, 26 and 60 were nearer exemplar 10; the median and fragment pass left full-height cuts. The bend near x=168 was also severed. Face 48 is entirely brown; 26 spans brown and cyan; 60 also touches the substrate and the olive tip. Retain the source-supported contacts through these mixed faces.",
            "The adjacent narrow upper-edge faces include 35, 56, 79, 106, 127 and 133. Lower-edge 77, 67, 109, 129 and 157 include brown and/or substrate. The original numeric median did not reconstruct either contact. Fit one cyan/brown crossing and one brown/substrate crossing per column within visually traced corridors, honouring the two locked junctions.",
            "On the two outer wings the isolated label-10 seams formed on 5/43/33 (between 1 and 2), 20/61/84 (2 and 3), and 90/105/108 (3 and 4). Face 68 was a false 2 between 3 and 4. Use only the two observed materials on each seam. All 417 pixels of olive core face 159 remain 10. Face 135 is a mixed transition from that wedge into blue 5. The first few pixels of the wedge at x=169 are a low-contrast contact estimate.",
            "The left lower pocket began with rust-like fills 352 and 343 directly assigned 9. The allowed lower classes included 9, so it survived. The 3x3 median left 38 of 54 pixels as 9 on 352. Face 349 began as 1; lower filtering spread 9 into its contact. Face 354 is an orange edge darkened at the frame but classified as 9 through its full depth. The separate left-hand slivers continue onto 335/337/351. Use only olive 10 and orange 11 locally, split mixed faces against the denoised pixels and follow the lower edge through the short left-facing tip."
        ],
        pixels=dict(total=int(result.size),changed=int(changes.sum()),
                    upper=int(np.count_nonzero(upper!=exact)),lower=int(np.count_nonzero(lower!=exact)),
                    upper_changed_xyxy=box(upper!=exact),lower_changed_xyxy=box(lower!=exact),
                    old_pocket_pixels=int(pocket.sum()),locked_incident_pixels=int(frozen.sum()),
                    locked_incident_changes=0,changes_in_preprocessing_mask=0),
        validation=checks, locked_full_branches=locks,
        review_xyxy=dict(crown=[95,0,177,44],left_wing=[0,0,111,75],right_wing=[168,0,229,85],
                         lower_left=[0,270,115,332],short_tip=[9,293,36,307]),
        outside_target="Separate rust fragments at x=118..158 and x=214..228 on the lower contact remain outside the requested left-side check. Their exact labels are unchanged.",
        face_table=face_table(owners, fills, assigned, stages, result))
    path = OUT / "face_audit.json"
    path.write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    assert read(path)["pixels"]["changed"] == int(changes.sum())
    print(json.dumps(report["pixels"]))


if __name__ == "__main__":
    main()

