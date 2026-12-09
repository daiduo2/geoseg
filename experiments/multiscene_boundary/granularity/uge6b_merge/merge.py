"""Replay visually selected face merges on the accepted Uge 6b partition."""
import base64
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from skimage.measure import label

from review import BOX, HERE, OUT, PARENT, dump, edge_image, read
from continuous_review import heat
from geoseg.preprocessing.label_merge import merge_artifact_labels

# Compact faces at the western entrance, reviewed against their source footprints.
PICKS = [187, 188, 191, 196]


def merge():
    rgb, base, before, palette, cc, rows = read()
    session = json.loads((PARENT / "session1.json").read_text(encoding="utf8"))
    parent = session["rounds"][0]
    assert tuple(parent["box"]) == BOX and parent["level"] == 32
    assert base64.b64decode(parent["codes"]) == before.tobytes()
    assert base64.b64decode(session["palette"]) == palette.tobytes()
    h,w = cc.shape
    x,y,r,b = BOX
    roi = np.zeros((h,w), bool)
    roi[y:b,x:r] = True
    # Freeze the crest and descending limbs, as well as every crossing of
    # the old 16-level interfaces. Permit only selected fine faces to change.
    lock = ~roi | (np.arange(w)[None,:] >= 490)
    parts = {row["id"]:row for row in rows}
    after = before.copy()
    ledger = []
    for i in PICKS:
        row = parts[i]
        region = cc == i
        assert not np.any(region & lock)
        coarse, = np.unique(base[region])
        local = np.where(base == coarse, after.astype(np.int16), -1)[y:b,x:r].copy()
        mask = region[y:b,x:r]
        # Give just this reviewed footprint an explicit temporary owner. This
        # prevents the neighbor pass from merging a second component by overlap.
        local[mask] = 128
        merged = merge_artifact_labels(local, min_area_frac=0, connectivity=1, artifact_labels=[128])
        np.testing.assert_array_equal(local[~mask],merged[~mask])
        target, = np.unique(merged[mask])
        assert target >= 32 and 16+(target-32)//2 == coarse
        after[region] = target
        ledger.append(dict(id=i, seed=row["xy"], size=row["area"], before=row["code"], after=int(target)))
    assert np.array_equal(np.where(after>=32, 16+(after.astype(int)-32)//2, after),base)
    equal = after == before
    assert equal[lock].all()
    np.testing.assert_array_equal(edge_image(after)[lock],edge_image(before)[lock])
    np.testing.assert_array_equal(palette[after][lock],palette[before][lock])
    changed = ~equal
    assert not (changed & ~np.isin(cc,PICKS)).any()
    end = label(after, connectivity=1,background=-1)
    sizes = np.bincount(end.ravel())
    for item in rows:
        region = cc == item["id"]
        new, = np.unique(end[region])
        item.update(final_area=int(sizes[new]), final_cc=int(new), footprint_unchanged=bool(
            equal[region].all() and sizes[new]==item["area"]))
    observed = ~ndi.binary_dilation(np.array(Image.open(OUT/"uge6b/repair_mask.png"))!=0,iterations=3)
    views=[]; stats=[]
    for arr in (before,after):
        solid=palette[arr]
        edges=rgb.copy()
        edges[edge_image(arr)]=[45,34,58]
        error=np.linalg.norm(rgb.astype(float)-solid,axis=2)
        areas=np.bincount(label(arr,connectivity=1,background=-1).ravel())[1:]
        stats.append(dict(components=len(areas),tiny=int((areas<16).sum()),
                          roi_error=float(error[roi&observed].mean()),whole_error=float(error[observed].mean())))
        views.append([Image.fromarray(im) for im in (solid,edges,heat(error))])
    sheet=Image.new("RGB",(1450,845),"white")
    pen=ImageDraw.Draw(sheet)
    font=ImageFont.truetype("msyh.ttc",18)
    for col,title in enumerate(["合并前 · 上轮局部 32 档接受版","合并后 · 保留右肩长带"]):
        dx=10+col*722
        pen.text((dx,3),title,font=font,fill="#173e48")
        for k,name in enumerate(["纯色重建","实际标签边界","残差 · RGB 距离 0–48"]):
            dy=33+k*269
            pen.text((dx,dy),name,font=font,fill="#173e48")
            sheet.paste(views[col][k],(dx,dy+29))
    sheet.save(HERE/"comparison.png")
    removed=sum(row["final_area"]>=16 for row in rows)
    base_areas = np.bincount(label(base, connectivity=1, background=-1).ravel())[1:]
    base_tiny = int((base_areas < 16).sum())
    stats_out=dict(box=BOX, lock_x_from=490, base_tiny=base_tiny, new_footprints=len(rows),
                   new_joined_nontiny=removed,old_tiny_replaced=base_tiny-(stats[0]["tiny"]-len(rows)),
                   changed=int(changed.sum()),outside_labels=int(changed[~roi].sum()),
                   outside_edges=int((edge_image(before)!=edge_image(after))[~roi].sum()),
                   outside_rgb=int(np.any(palette[before]!=palette[after],axis=2)[~roi].sum()),
                   locked_edge_changes=int((edge_image(before)!=edge_image(after))[lock].sum()),
                   before=stats[0],after=stats[1],merges=ledger)
    dump(HERE/"checks.json",stats_out)
    dump(HERE/"lineage.json",rows)
    print(json.dumps(stats_out))
    step=dict(parent=1,kind="merge",box=list(BOX),level=32,merges=ledger,lockFromX=490,
              note="西侧入口合回 4 个细碎面，改动 10 像素。小块 186 → 182。右肩双峰、下倾长带与框外边界逐像素冻结。",
              codes=base64.b64encode(after.tobytes()).decode())
    session["rounds"].append(step)
    dump(HERE/"session2.json",session)


if __name__=="__main__":
    merge()
