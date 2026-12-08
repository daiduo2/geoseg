"""Deterministic boundary candidates on one context crop. All distances are in crop pixels."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2lab
from skimage.filters import sobel
from skimage.segmentation import watershed

from geoseg.api import boundary_union, split_label_by_color_components


_BAND = 3
_MIN_AREA = 6
_MATCH_DE = 12.0  # Euclidean CIELAB distance (Delta E 76)


def _relocate(rgb, labels, writable, repair):
    # Adapt run_denoised.refine_structural's frozen cores and RGB watershed.
    # Bound the band at real label contacts, so a crop edge alone cannot move.
    contact = boundary_union(labels)
    if not contact.any():
        return labels.copy()
    depth = ndi.distance_transform_edt(~contact)
    band = writable & (depth < _BAND)
    if not band.any():
        return labels.copy()

    if repair.any():
        nearest = ndi.distance_transform_edt(repair, return_distances=False, return_indices=True)
        rgb = rgb[tuple(nearest)]
    gradient = np.maximum.reduce([sobel(channel.astype(float)) for channel in np.moveaxis(rgb, 2, 0)])
    if not gradient[band].any():
        return labels.copy()

    ids, inverse = np.unique(labels, return_inverse=True)
    codes = inverse.reshape(labels.shape).astype(np.int32) + 1  # watershed reserves zero
    markers = np.where(band, 0, codes)
    for code in np.unique(codes[band]):
        components, _ = ndi.label(codes == code)
        for i, box in enumerate(ndi.find_objects(components), 1):
            component = components[box] == i
            if not markers[box][component].any():
                # Thin, fully editable component: retain its deepest pixels as seeds.
                core = component & (depth[box] == depth[box][component].max())
                markers[box][core] = code
    return ids[watershed(gradient, markers) - 1]


def _despike(labels, writable):
    # A 3x3 binary median per class gives a categorical majority independent
    # of label numbering. If no class has five votes the original pixel wins.
    result = labels.copy()
    neighbors = ndi.binary_dilation(writable, structure=np.ones((3, 3), dtype=bool))
    for value in np.unique(labels[neighbors]):
        majority = ndi.median_filter(labels == value, size=3, mode="nearest")
        result[writable & majority] = value
    return result


def _palette(rgb, lab, labels, editable, valid):
    # Choose a real colour mode even if an over-merged label has two equal
    # populations. An ordinary median could fall halfway between the two.
    r, g, b = (rgb.astype(np.int32) // 16).transpose(2, 0, 1)
    bins = (r * 16 + g) * 16 + b
    palette = {}
    for value in np.unique(labels[valid]):
        mask = valid & (labels == value)
        context = mask & ~editable
        samples = context if context.any() else mask
        mode = np.bincount(bins[samples]).argmax()
        palette[int(value)] = np.median(lab[samples & (bins == mode)], axis=0)
    return palette


def _split(rgb, labels, editable, writable, valid):
    lab = rgb2lab(rgb)
    palette = _palette(rgb, lab, labels, editable, valid)
    result = labels.copy()
    occupied = set(map(int, np.unique(labels)))
    fresh = 1
    for host in np.unique(labels[writable]):
        samples = valid & (labels == host)
        pixels = rgb[samples]
        if len(pixels) < _MIN_AREA or np.all(pixels == pixels[0]):
            continue
        # The project splitter handles colour clustering, connected components,
        # and nearest-survivor fill. Its IDs are temporary, local to this host.
        parts = split_label_by_color_components(
            samples.astype(np.int32), rgb, 1, k=2, min_component_area=_MIN_AREA, seed=42
        )
        for part in np.unique(parts[writable & samples]):
            region = samples & (parts == part)
            color = np.median(lab[region], axis=0)
            host_distance = np.linalg.norm(color - palette[int(host)])
            if host_distance <= _MATCH_DE:
                continue
            # Only move pixels that actually support the proposed colour.
            support = np.linalg.norm(lab[region] - color, axis=1) <= _MATCH_DE
            if np.count_nonzero(support) < _MIN_AREA:
                continue
            change = region.copy()
            change[region] = support
            change &= writable
            if not change.any():
                continue
            matches = sorted((np.linalg.norm(color - p), key) for key, p in palette.items())
            if matches[0][0] <= _MATCH_DE:
                if len(matches) > 1 and matches[1][0] - matches[0][0] < 3:
                    continue  # similar context colours do not establish an ID
                target = matches[0][1]
            else:
                while fresh in occupied:
                    fresh += 1
                target = fresh
                occupied.add(target)
                palette[target] = color
                if target > np.iinfo(result.dtype).max:
                    result = result.astype(np.promote_types(result.dtype, np.min_scalar_type(target)))
            result[change] = target
    return result


def apply(
    action: str,
    rgb: np.ndarray,
    labels: np.ndarray,
    editable: np.ndarray,
    repair: np.ndarray | None = None,
) -> np.ndarray:
    """Return an independent integer label crop. True repair pixels are held fixed.

    keep and defer both preserve the prior. relocate only regrows existing
    boundaries. split may allocate a positive ID unused in this context crop.
    """
    if action not in ("split", "relocate", "despike", "keep", "defer"):
        raise ValueError(f"Unknown boundary action {action!r}")
    labels, rgb, editable = map(np.asarray, (labels, rgb, editable))
    if labels.ndim != 2 or labels.dtype.kind not in "iu":
        raise ValueError("labels must be a 2D integer array")
    if rgb.shape != labels.shape + (3,) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be an aligned uint8 RGB array")
    if editable.shape != labels.shape or editable.dtype != bool:
        raise ValueError("editable must be an aligned boolean mask")
    repair = np.zeros_like(editable) if repair is None else np.asarray(repair, dtype=bool)
    if repair.shape != labels.shape:
        raise ValueError("repair must have the same shape as labels")
    writable = editable & ~repair
    if action in ("keep", "defer") or not writable.any():
        return labels.copy()
    if action == "despike":
        return _despike(labels, writable)
    if action == "relocate":
        return _relocate(rgb, labels, writable, repair)
    return _split(rgb, labels, editable, writable, ~repair)
