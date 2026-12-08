"""Frozen 4→16→64 and adaptive 16-start quantization on one ordered axis.

Precedents: src/geoseg/modules/segment_engines/regional/split_merge.py
(fuse_with_freeze) and experiments/archive/2026-07-fig6-colorbar/
exp_color_residual_refinement.py (masked residual and regional proposals).
This experiment fixes a single RGB for each (resolution, ordinal) for its
entire run. A label is a palette key, not a rank across mixed resolutions.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label as components
from skimage.segmentation import watershed


_MIN_AREA = 16
_LOW = 12.0          # mean RGB Euclidean distance, on the 0..255 scale
_GAIN = 2.0          # minimum improvement to introduce a finer interval
_COARSE_COST = 1.0   # permitted mean residual increase to remove detail
_OFFSET = {4: 1, 16: 5, 64: 21}


def _children(raw, parent, observed):
    """Remove unsupported 4-connected islands without crossing the parent."""
    cc = components(np.where(parent, raw, -1), background=-1, connectivity=1)
    support = np.bincount(cc[observed & parent], minlength=int(cc.max()) + 1)
    keep = parent & (support[cc] >= _MIN_AREA)
    if np.array_equal(keep, parent):
        return raw[parent]
    if not keep.any():
        votes = raw[parent & observed]
        if not votes.size:
            votes = raw[parent]
        return np.bincount(votes).argmax()
    # Flat watershed extends the retained seeds in geodesic distance. A large
    # sibling between two islands, holes, and the parent outline are barriers.
    seeds = np.where(keep, raw + 1, 0)
    return watershed(np.zeros_like(raw), seeds, mask=parent, connectivity=1)[parent] - 1


def _hierarchy(axis, observed):
    finest = np.minimum((axis * 64).astype(np.int32), 63)
    parent = np.zeros_like(finest)
    parent_cc = np.ones_like(finest)
    levels = {}
    groups = {}
    for k in (4, 16, 64):
        # Ancestor cleanup may have reassigned a small island. Keep its
        # descendants inside that ancestor's four legal slots.
        raw = np.clip(finest // (64 // k), 4 * parent, 4 * parent + 3)
        bins = raw.copy()
        for i, box in enumerate(ndi.find_objects(parent_cc), 1):
            region = parent_cc[box] == i
            bins[box][region] = _children(raw[box], region, observed[box])
        # A decision unit is one child ordinal of ONE connected parent.
        # There are at most four outcomes there, including retained parent IDs.
        groups[k] = (parent_cc - 1) * 4 + bins % 4
        levels[k] = bins + _OFFSET[k]
        parent = bins
        parent_cc = components(bins, background=-1, connectivity=1)
    return levels, groups


def _palette(rgb, levels, observed):
    palette = np.zeros((85, 3), np.uint8)
    for k, labels in levels.items():
        for key in np.unique(labels):
            pixels = rgb[(labels == key) & observed]
            if not pixels.size:
                # Only reachable at the root when every pixel is repaired.
                pixels = rgb[labels == key]
            palette[key] = np.rint(np.median(pixels, axis=0))
    return palette


def _unit_means(values, units, observed):
    ids = units[observed]
    n = np.bincount(ids, minlength=int(units.max()) + 1)
    total = np.bincount(ids, weights=values[observed], minlength=len(n))
    return total / np.maximum(n, 1), n


def _run(levels, groups, palette, errors, rgb, observed, start):
    labels = levels[start].copy()
    locked = np.zeros_like(observed)
    rounds = []

    def record(stage, before, old_lock, decisions):
        residual = np.linalg.norm(rgb - palette[labels], axis=2)
        changed = labels != before
        rgb_changed = np.any(palette[labels] != palette[before], axis=2)
        item = {
            "stage": stage, **decisions,
            "frozen_pixels": int(locked.sum()), "frozen_fraction": float(locked.mean()),
            "newly_frozen_pixels": int((locked & ~old_lock).sum()),
            "label_changes": int(changed.sum()), "rgb_changes": int(rgb_changed.sum()),
            "frozen_label_changes": int((changed & old_lock).sum()),
            "frozen_rgb_changes": int((rgb_changed & old_lock).sum()),
            "mean_rgb_l2": float(residual.mean()),
            "observed_mean_rgb_l2": float(residual[observed].mean()) if observed.any() else None,
        }
        if item["frozen_label_changes"] or item["frozen_rgb_changes"]:
            raise RuntimeError("Frozen reconstruction changed")
        rounds.append(item)

    def freeze_low(k):
        # Lock coherent regions. Pixelwise thresholding would draw a new
        # contour along the residual cutoff inside an otherwise uniform bin.
        units = groups[k]
        base = k // 4
        mean, n = _unit_means(errors[base], units, observed)
        active = ~locked & (labels == levels[base])
        low = active & (mean[units] <= _LOW) & (n[units] > 0)
        unsupported = active & (n[units] < _MIN_AREA)
        locked[low | unsupported] = True
        return {"low_residual_pixels": int(low.sum()),
                "unsupported_pixels": int((unsupported & ~low).sum())}

    empty = locked.copy()
    if start == 4:
        initial = freeze_low(16)
        record("start4", labels, empty, initial)
    else:
        record("start16", labels, empty, {})
        before = labels.copy()
        coarse = levels[4]
        # Select a resolution on complete connected 16-bin regions. Coarsening
        # can erase their mutual boundary, but cannot create a boundary.
        units = components(labels, background=-1, connectivity=1)
        mean4, n = _unit_means(errors[4], units, observed)
        mean16, _ = _unit_means(errors[16], units, observed)
        # A small but supported high-error child can be invisible in the
        # parent's mean. Preserve that region's opportunity to refine.
        children = groups[64]
        old_child, count = _unit_means(errors[16], children, observed)
        new_child, _ = _unit_means(errors[64], children, observed)
        needs_fine = (count >= _MIN_AREA) & (old_child > _LOW) & (old_child - new_child >= _GAIN)
        accept = (n < _MIN_AREA) | ((mean4 <= _LOW) & (mean4 <= mean16 + _COARSE_COST))
        veto = np.unique(units[needs_fine[children]])
        vetoed = int(accept[veto].sum())
        accept[veto] = False
        use_coarse = accept[units]
        labels[use_coarse] = coarse[use_coarse]
        locked[use_coarse] = True
        decisions = {"accepted_coarse_regions": int(accept[1:].sum()),
                     "retained_16_regions": int((~accept[1:]).sum()),
                     "coarsen_vetoed_for_fine_detail": vetoed,
                     "coarse_pixels": int(use_coarse.sum()), **freeze_low(64)}
        record("choose4_or_16", before, empty, decisions)

    for k in ((16, 64) if start == 4 else (64,)):
        before, old_lock = labels.copy(), locked.copy()
        units = groups[k]
        active_units = np.unique(units[~locked])
        old, _ = _unit_means(errors[k // 4], units, observed)
        fine, _ = _unit_means(errors[k], units, observed)
        gain = old - fine
        accept = gain >= _GAIN
        take = ~locked & accept[units]
        labels[take] = levels[k][take]
        # Rejected units keep their current ID and RGB for all later rounds.
        locked |= ~take
        decisions = {"accepted_units": int(accept[active_units].sum()),
                     "rejected_gain_units": int((~accept[active_units]).sum()),
                     "accepted_pixels": int(take.sum()),
                     "rejected_gain_pixels": int((~old_lock & ~take).sum())}
        if k < 64:
            decisions.update(freeze_low(64))
        else:
            decisions["finest_level_pixels"] = int(take.sum())
            locked[:] = True
        record(f"refine{k}", before, old_lock, decisions)

    keys, counts = np.unique(labels, return_counts=True)
    return labels, palette[labels], {
        "rounds": rounds, "minimum_observed_area": _MIN_AREA,
        "low_mean_rgb_l2": _LOW, "min_gain_rgb_l2": _GAIN,
        "coarse_cost_rgb_l2": _COARSE_COST, "repair_pixels": int((~observed).sum()),
        "label_offsets": {str(k): v for k, v in _OFFSET.items()},
        "pixels_per_label": dict(zip(map(str, keys), map(int, counts))),
    }


def candidates(
    rgb: np.ndarray, axis: np.ndarray, repair: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray, dict]]:
    """Return two deterministic candidates. True repair pixels carry no fit weight.

    Labels 1..4, 5..20 and 21..84 encode the 4-, 16- and 64-bin levels.
    Diagnostics distinguish early low-residual freezes, gain rejections and
    termination at the finest level. RGB residuals use Euclidean distance.
    """
    rgb, axis, repair = map(np.asarray, (rgb, axis, repair))
    if axis.ndim != 2 or not axis.size or rgb.shape != (*axis.shape, 3):
        raise ValueError("Expected nonempty HxW axis and aligned HxWx3 RGB")
    if rgb.dtype != np.uint8 or repair.dtype != np.bool_ or repair.shape != axis.shape:
        raise ValueError("Expected uint8 RGB and aligned boolean repair mask")
    if axis.dtype.kind not in "fiu" or not np.isfinite(axis).all() or axis.min() < 0 or axis.max() > 1:
        raise ValueError("Expected finite ordered color coordinates in [0, 1]")
    observed = ~repair
    levels, groups = _hierarchy(axis, observed)
    palette = _palette(rgb, levels, observed)
    palette.setflags(write=False)
    image = rgb.astype(np.float32)
    errors = {k: np.linalg.norm(image - palette[ids], axis=2) for k, ids in levels.items()}
    return {name: _run(levels, groups, palette, errors, image, observed, start)
            for name, start in (("freeze4_16_64", 4), ("adaptive16", 16))}
