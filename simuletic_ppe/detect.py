# Copyright 2026 Simuletic. Research and testing only.
# SPDX-License-Identifier: LicenseRef-Simuletic-PPE-Community-1.0
"""Run a Simuletic research checkpoint on one or more images. Output JSON Lines."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import RfDetrForObjectDetection

from .filter_ppe import keep_indices, overlap


def read(p):
    return json.loads(Path(p).read_text())


def project(row, sz, dims, W, H, factor):
    w, h, left, top = dims
    cx, cy, u, v = ((row * sz - [left, top, 0, 0]) / [w, h, w, h]) * [W, H, W, H]
    r = u * factor / 2
    s = v * factor / 2
    return (
        np.clip([cx - r, cy - s, cx + r, cy + s], [0] * 4, [W, H, W, H])
        .round(2)
        .tolist()
    )


@torch.inference_mode()
def predict(net, filename, cfg, device, mode="same"):
    im = cv2.imread(str(filename), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("Could not decode " + str(filename))
    H, W = im.shape[:2]
    sz = cfg["size"]
    w, h = max(1, round(sz * W / max(H, W))), max(1, round(sz * H / max(H, W)))
    left = (sz - w) // 2
    top = (sz - h) // 2
    a = cv2.resize(
        cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (w, h), interpolation=cv2.INTER_LINEAR
    )
    a = cv2.copyMakeBorder(
        a,
        top,
        sz - top - h,
        left,
        sz - left - w,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    t = torch.from_numpy(a).to(device).permute(2, 0, 1).float()[None] / 255.0
    t = (t - t.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / t.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    y = net(pixel_values=t)
    scores = y.logits[0].sigmoid().cpu().numpy()
    boxes = y.pred_boxes[0].cpu().numpy()
    order = np.argsort(-scores.ravel(), kind="stable")[:100]
    found = []
    for i, c in zip(*np.unravel_index(order, scores.shape)):
        key = cfg["classes"][c]
        s = round(float(scores[i, c]), 7)
        if s < cfg["thresholds"][key]:
            continue
        args = (boxes[i], sz, (w, h, left, top), W, H)
        item = {"class": key, "score": s, "box_xyxy": project(*args, 1)}
        found.append(item)
    kept = [found[i] for i in keep_indices(found, mode)]
    pairs = {"hardhat": "no_hardhat", "vest": "no_vest"}
    conflicts = [
        [i, j]
        for i, a in enumerate(kept)
        for j, b in enumerate(kept)
        if pairs.get(a["class"]) == b["class"]
        and overlap(a["box_xyxy"], b["box_xyxy"]) >= 0.5
    ]
    return {
        "image": str(filename),
        "size_wh": [W, H],
        "detections": kept,
        "filter": mode,
        "suppressed": len(found) - len(kept),
        "review_pairs": conflicts,
    }
