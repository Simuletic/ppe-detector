# Copyright 2026 Simuletic. Research and testing only.
# SPDX-License-Identifier: LicenseRef-Simuletic-PPE-Community-1.0
"""Experimental placement review for PPE-04 with COCO keypoints. No identity tracking."""

from math import hypot


def mean(p):
    return [sum(x) / len(p) for x in zip(*p)]


def dist(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def anchors(person):
    left, top, right, bottom = person["box"]
    h = bottom - top
    if h < 48:
        return None
    kp = person["joints"]

    def points(ids):
        return [kp[i][:2] for i in ids if kp[i][2] >= 3.0]

    face = points(range(5))
    shoulders = points([5, 6])
    hips = points([11, 12])
    if len(shoulders) < 2:
        return None
    s = mean(shoulders)
    t = mean(hips) if hips else [s[0], s[1] + h * 0.37]
    scale = min(0.72 * h, max(0.27 * h, dist(s, t), dist(*shoulders) * 0.93))
    head = mean(face) if len(face) >= 2 else None
    # The crown is usually slightly above face keypoints. Allow for bent workers.
    if head:
        head = [head[0], head[1] - 0.12 * scale]
    return dict(
        head=head,
        chest=mean([s, t]),
        wrists=points([9, 10]),
        scale=scale,
        torso_visible=bool(hips) or bottom - s[1] > 0.8 * scale,
    )


def review(frame):
    people = frame["people"]
    geom = list(map(anchors, people))
    bins = [dict(worn=[], bare=[], held=[], on=[], off=[]) for _ in people]
    uncertain = [set() for _ in people]
    for j, d in enumerate(frame["detections"]):
        c = d["class"]
        x, y, X, Y = d["box_xyxy"]
        mid = [(x + X) / 2, (y + Y) / 2]
        width = X - x
        height = Y - y
        choices = []
        for i, g in enumerate(geom):
            if not g:
                continue
            u = g["scale"]
            head = g["head"]
            gap = dist(mid, head) / u if head else 99.0
            if (
                c in ("hardhat", "no_hardhat")
                and 0.10 <= width / u <= 1.05
                and 0.07 <= height / u <= 1.05
            ):
                if head and gap <= 0.34 and mid[1] < head[1] + 0.23 * u:
                    choices.append(
                        (gap / 0.34, i, "worn" if c == "hardhat" else "bare")
                    )
                elif c == "hardhat" and gap > 0.56 and g["wrists"]:
                    wrist = min(dist(mid, w) for w in g["wrists"]) / u
                    if wrist <= 0.34:
                        choices.append((wrist / 0.34, i, "held"))
            if (
                c in ("vest", "no_vest")
                and g["torso_visible"]
                and height > 0.33 * u
                and width > 0.14 * u
            ):
                torso = dist(mid, g["chest"]) / u
                if torso <= 0.49:
                    choices.append((torso / 0.49, i, "on" if c == "vest" else "off"))
        if not choices:
            continue
        choices.sort()
        # One item cannot be given to two people. Reject close ties or shared head/wrist evidence.
        near = [z for z in choices if z[0] - choices[0][0] < 0.20]
        if len(near) > 1 or len({z[2] for z in choices}) > 1:
            for _, i, key in choices:
                uncertain[i].add("vest" if key in ["on", "off"] else "helmet")
            continue
        _, i, key = choices[0]
        bins[i][key].append(j)
    output = []
    for i, b in enumerate(bins):
        helmet = vest = "unknown"
        if "helmet" not in uncertain[i]:
            if b["worn"] and not b["bare"]:
                helmet = "on_head"
            elif b["bare"] and not b["worn"]:
                helmet = "in_hand" if b["held"] else "no_helmet"
        if "vest" not in uncertain[i]:
            if b["on"] and not b["off"]:
                vest = "on"
            if b["off"] and not b["on"]:
                vest = "off"
        issues = []
        if helmet in ["in_hand", "no_helmet"]:
            issues.append(helmet)
        if vest == "off":
            issues.append("no_vest")
        output.append(
            dict(
                person_index=i,
                helmet=helmet,
                vest=vest,
                review_issues=issues,
                unresolved=helmet == "unknown" or vest == "unknown",
                competing_assignments=sorted(uncertain[i]),
                evidence_indices=b,
            )
        )
    return output
