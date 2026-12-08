"""Identify short excursions on an x-traceable, directed two-material contact."""

import numpy as np


def locate(rgb, labels, editable, repair):
    """Use only the current labels and observed RGB. Coordinates are crop-local."""
    h, w = labels.shape
    change = (labels[1:] != labels[:-1]) & editable[1:] & editable[:-1]
    rows, cols = np.nonzero(change)
    traces = {}
    for row, col in zip(rows, cols):
        pair = (int(labels[row, col]), int(labels[row + 1, col]))
        traces.setdefault(pair, {}).setdefault(int(col), []).append(int(row + 1))

    # Vertical RGB differences on true grid faces. Allow one pixel for ink width.
    jumps = np.zeros((h, w))
    jumps[1:] = np.linalg.norm(np.diff(rgb.astype(float), axis=0), axis=2)
    score = np.maximum.reduce((jumps, np.roll(jumps, -1, axis=0), np.roll(jumps, 1, axis=0)))
    proposals = []
    for pair, trace in traces.items():
        for left in sorted(trace):
            for span in range(4, 13):
                right = left + span
                all_x = np.arange(left - 2, right + 3)
                if any(len(trace.get(x, ())) != 1 for x in all_x):
                    continue
                path = np.array([trace[x][0] for x in all_x])
                slope = (path[-3] - path[2]) / span
                if abs(slope) > 1:
                    continue
                chord = np.rint(path[2] + slope * (all_x - left)).astype(int)
                offsets = path - chord
                if np.max(np.abs(offsets[[0, 1, -2, -1]])) > 1:
                    continue
                # Both shoulders, plus their exterior context, must follow observed contrasts.
                if min(chord.min(), path.min()) < 3 or max(chord.max(), path.max()) >= h - 3:
                    continue
                if any(
                    repair[min(a, b) - 2 : max(a, b) + 3, x].any()
                    for x, a, b in zip(all_x, path, chord)
                ):
                    continue
                at_chord = score[chord, all_x]
                if min(at_chord[2], at_chord[-3]) < 8 or np.mean(at_chord[2:-2] >= 8) < 0.75:
                    continue
                tip = 3 + int(np.argmax(np.abs(offsets[3:-3])))
                depth = abs(offsets[tip])
                if depth < 3 or np.any(offsets[3:-3] * np.sign(offsets[tip]) < -1):
                    continue
                if score[path[tip], all_x[tip]] + 8 > at_chord[tip]:
                    continue
                proposals.append((int(depth), span, left, right, pair, path[2:-2], chord[2:-2]))
    mask = np.zeros_like(editable)
    accepted = []
    # Resolve overlapping descriptions of the same turn before calling the old solver.
    for depth, span, left, right, pair, path, chord in sorted(
        proposals, key=lambda p: (-p[0], p[1], p[2], p[4])
    ):
        if any(
            p["pair"] == list(pair) and p["left"] < right and left < p["right"] for p in accepted
        ):
            continue
        for i in range(1, span):
            col = left + i
            top = min(path[i], chord[i]) - 2
            bottom = max(path[i], chord[i]) + 2
            mask[top : bottom + 1, col] |= np.isin(labels[top : bottom + 1, col], pair)
        accepted.append(
            dict(
                pair=list(pair),
                left=left,
                right=right,
                depth=depth,
                shoulder_y=[int(path[0]), int(path[-1])],
            )
        )
    return mask & editable & ~repair, accepted
