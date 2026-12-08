"""Guarded local splits on connected parents of the spatial-median scalar field.

Exploratory follow-up to inspecting the first two adaptive maps. Splits are
nested across 4/8/16/32. A rejected parent becomes immutable. Repair coverage,
mean observed RGB gain and internal boundary burden enter the decision.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label as components

from run_lab import edge_arrays, quantize


def guarded(rgb, axis, repair):
    scalar = ndi.median_filter(axis, size=5)
    observed = ~ndi.binary_dilation(repair, iterations=3)
    pal = np.zeros((61,3), np.uint8)
    offset = {4:0, 8:4, 16:12, 32:28}
    levels = {}
    for k, start in offset.items():
        labels = quantize(scalar,k) + start
        levels[k] = labels
        for idx in np.unique(labels):
            pixels = rgb[(labels==idx)&observed]
            if not len(pixels):
                pixels=rgb[labels==idx]
            pal[idx] = np.median(pixels,axis=0)
    labels = levels[4].copy()
    locked = np.zeros(axis.shape,bool)
    rounds = []
    for k in (8,16,32):
        old=labels.copy()
        old_lock=locked.copy()
        proposed=levels[k]
        parts=components(np.where(locked,-1,labels),background=-1,connectivity=1)
        changes,log=[],{}
        for i,box in enumerate(ndi.find_objects(parts),1):
            if box is None:
                continue
            u=parts[box]==i
            use=u & observed[box]
            n=int(use.sum())
            new=proposed[box]
            before=labels[box]
            data=rgb[box].astype(float)
            cost0=np.linalg.norm(data-pal[before],axis=2)
            cost1=np.linalg.norm(data-pal[new],axis=2)
            new_edges=0
            for e,both in zip(edge_arrays(new),(u[:,1:]&u[:,:-1],u[1:]&u[:-1])):
                new_edges+=np.count_nonzero(e&both)
            if n<24:
                reason="small_observed"
            elif k>=16 and 1-n/u.sum()>.25:
                reason="repair_dominated"
            elif cost0[use].mean()<=9:
                reason="low_residual"
            elif cost0[use].mean()-cost1[use].mean() < 1.5+18*new_edges/n:
                reason="small_gain_per_added_edge"
            else:
                reason="split"
            log[reason]=log.get(reason,0)+1
            if reason=="split":
                before[u]=new[u]
                changes.append(n)
            else:
                locked[box][u]=True
        if k==32:
            locked[:]=True
        assert np.array_equal(labels[old_lock],old[old_lock])
        residual=np.linalg.norm(rgb.astype(float)-pal[labels],axis=2)
        rounds.append({"stage":f"to{k}","decisions":log,"accepted_regions":len(changes),
                       "frozen_fraction":float(locked.mean()),"frozen_label_changes":0,"frozen_rgb_changes":0,
                       "label_changes":int(np.sum(old!=labels)),"mean_rgb_l2":float(residual.mean()),
                       "observed_mean_rgb_l2":float(residual[observed].mean())})
    return labels,pal[labels],{"rounds":rounds,"trial":"exploratory after initial visual review",
                              "thresholds":{"halo_px":3,"min_observed":24,"max_repair_fraction_from16":.25,
                                            "low_rgb":9,"minimum_gain":1.5,"edge_cost":18},
                              "label_offsets":offset}


if __name__=="__main__":
    from run_lab import inputs, PANELS, OUT, record, export_table
    rgb,masks=inputs()
    for p in PANELS:
        x=guarded(rgb[p],np.load(OUT/p/"axis.npy"),masks[p])
        record(p,"guard32",rgb[p],masks[p],*x)
    export_table()
