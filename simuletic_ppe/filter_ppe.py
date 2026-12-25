# Copyright 2026 Simuletic. Research and testing only.
# SPDX-License-Identifier: LicenseRef-Simuletic-PPE-Community-1.0
"""Greedy suppression following the frozen class thresholds. Pixel or normalized XYXY boxes."""


def overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def keep_indices(detections, mode="paired"):
    """In paired mode hardhat and no_hardhat compete, as do vest and no_vest."""
    if mode == "raw":
        return list(range(len(detections)))
    if mode not in ("same", "paired"):
        raise ValueError(mode)

    def group(x):
        return x["class"].removeprefix("no_") if mode == "paired" else x["class"]

    kept = []
    for j in sorted(range(len(detections)), key=lambda i: -detections[i]["score"]):
        a = detections[j]
        if all(
            group(a) != group(detections[i])
            or overlap(a["box_xyxy"], detections[i]["box_xyxy"]) < 0.5
            for i in kept
        ):
            kept.append(j)
    return kept
