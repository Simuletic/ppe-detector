# Copyright 2026 Simuletic. Research and testing only.
# SPDX-License-Identifier: LicenseRef-Simuletic-PPE-Community-1.0
"""PPE-08. Extend placement only for otherwise bare heads. Detection thresholds stay fixed."""

from math import hypot

from .baseline import anchors, dist
from .baseline import review as previous_review


def box_distance(pt, box):
    x, y = pt[:2]
    a, b, c, d = box
    return hypot(max(a - x, 0, x - c), max(b - y, 0, y - d))


def contact(person, geom, box, weak=False):
    """Return contact evidence. Units are relative to the pose's torso scale."""
    if geom is None or geom["head"] is None:
        return None
    scale = geom["scale"]
    l, t, r, b = box
    w, h = (r - l) / scale, (b - t) / scale
    if not (0.16 <= w <= 0.80 and 0.16 <= h <= 0.85 and 0.45 <= w / h <= 2):
        return None
    centre = [(l + r) * 0.5, (t + b) * 0.5]
    if dist(centre, geom["head"]) < 0.65 * scale:
        return None
    for elbow_id, wrist_id in [(7, 9), (8, 10)]:
        elbow, wrist = (person["joints"][k] for k in (elbow_id, wrist_id))
        if min(elbow[2], wrist[2]) < 4:
            continue
        arm = dist(elbow, wrist)
        if not 0.13 <= arm / scale <= 0.94:
            continue
        edge = box_distance(wrist, box) / scale
        gap = dist(wrist, centre) / scale
        if gap > 0.60 or edge > 0.24:
            continue
        dx, dy = (wrist[0] - elbow[0]) / arm, (wrist[1] - elbow[1]) / arm
        u, v = (centre[0] - wrist[0]) / scale, (centre[1] - wrist[1]) / scale
        alignment = (dx * u + dy * v) / max(gap, 1e-6)
        tip = [wrist[0] + 0.22 * scale * dx, wrist[1] + 0.22 * scale * dy]
        along_arm = alignment >= 0.70 and box_distance(tip, box) <= 0.075 * scale
        # A low-scoring shell alongside the arm is a review suggestion only.
        if weak:
            between = [(wrist[k] + elbow[k]) * 0.5 for k in (0, 1)]
            if not (
                edge <= 0.06
                and box_distance(between, box) <= 0.065 * scale
                and gap <= 0.38
                and dist(centre, geom["chest"]) < 0.7 * scale
            ):
                continue
        elif not along_arm:
            continue
        return dict(
            wrist_joint=wrist_id,
            edge=round(edge, 4),
            centre=round(gap, 4),
            alignment=round(alignment, 4),
        )
    return None


def review(frame):
    result = previous_review(frame)
    people = frame["people"]
    geom = list(map(anchors, people))
    claimed = {
        j for row in result for group in row["evidence_indices"].values() for j in group
    }
    for row in result:
        row["placement_method"] = "original"
        row["carry_review"] = []
    for weak, items in [
        (False, frame["detections"]),
        (True, frame.get("weak_shells", [])),
    ]:
        for j, item in enumerate(items):
            if item["class"] != "hardhat" or (not weak and j in claimed):
                continue
            box = item["box_xyxy"]
            # Never borrow equipment from a nearby head. Reject shared wrists
            # even if a second worker has no resolvable head or elbow.
            if any(
                g and g["head"] and box_distance(g["head"], box) < 0.22 * g["scale"]
                for g in geom
            ):
                continue
            close = []
            for i, p in enumerate(people):
                scale = (
                    geom[i]["scale"] if geom[i] else 0.36 * (p["box"][3] - p["box"][1])
                )
                if any(
                    pt[2] >= 3 and box_distance(pt, box) <= 0.26 * scale
                    for pt in p["joints"][9:11]
                ):
                    close.append(i)
            if len(close) != 1:
                continue
            i = close[0]
            row = result[i]
            if row["helmet"] != "no_helmet":
                continue
            evidence = contact(people[i], geom[i], box, weak)
            if not evidence:
                continue
            if weak:
                row["carry_review"].append(dict(weak_shell_index=j, **evidence))
                continue
            row["helmet"] = "in_hand"
            row["evidence_indices"]["held"].append(j)
            row["review_issues"] = [
                "in_hand" if issue == "no_helmet" else issue
                for issue in row["review_issues"]
            ]
            row["placement_method"] = "brim"
            row["brim_contact"] = evidence
            claimed.add(j)
    return result
