# Copyright 2026 Simuletic. Research and testing only.
# SPDX-License-Identifier: LicenseRef-Simuletic-PPE-Community-1.0
"""Add worker pose and a gear review to PPE 04. This script never fetches weights."""

import hashlib
import json
from pathlib import Path

import cv2
import torch
import torchvision


def verify(path, sha):
    with open(path, "rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()
    if digest != sha:
        raise ValueError(f"Unexpected checksum for {path}")


def setup(root, weights, device):

    from .detect import RfDetrForObjectDetection, predict

    cfg = json.loads((root / "operating-point.json").read_text())
    verify(
        root / "model.safetensors",
        "103ab46e6ee1da587b0ed2ea337240229ad31e0417f068719206cd4e929f4da4",
    )
    verify(weights, "fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926")
    pose = torchvision.models.detection.keypointrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, min_size=640, max_size=1024
    )
    pose.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    pose.to(device).eval()
    detector = (
        RfDetrForObjectDetection.from_pretrained(
            root, local_files_only=True, use_safetensors=True
        )
        .to(device)
        .eval()
    )
    return cfg, detector, pose, predict


@torch.inference_mode()
def extract(path, models, device="cpu"):
    cfg, detector, pose, predict = models
    # Keep normal scores and suppression. Only retain additional hardhats
    # separately for manual carry review. They never enter indexed detections.
    floor = min(0.14, cfg["thresholds"]["hardhat"])
    relaxed = dict(cfg, thresholds=dict(cfg["thresholds"], hardhat=floor))
    result = predict(detector, path, relaxed, device)
    result["weak_shells"] = [
        d
        for d in result["detections"]
        if d["class"] == "hardhat" and d["score"] < cfg["thresholds"]["hardhat"]
    ]
    result["detections"] = [
        d for d in result["detections"] if d["score"] >= cfg["thresholds"][d["class"]]
    ]
    from .filter_ppe import overlap

    pairs = {"hardhat": "no_hardhat", "vest": "no_vest"}
    result["review_pairs"] = [
        [i, j]
        for i, a in enumerate(result["detections"])
        for j, b in enumerate(result["detections"])
        if pairs.get(a["class"]) == b["class"]
        and overlap(a["box_xyxy"], b["box_xyxy"]) >= 0.5
    ]
    pixels = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(pixels).permute(2, 0, 1).to(device).float() / 255
    pred = pose([x])[0]
    people = []
    for score, b, k, kc in zip(
        pred["scores"], pred["boxes"], pred["keypoints"], pred["keypoints_scores"]
    ):
        if float(score) < 0.75:
            continue
        people.append(
            dict(
                score=float(score),
                box=b.tolist(),
                joints=[xy[:2] + [q] for xy, q in zip(k.tolist(), kc.tolist())],
            )
        )
    result["people"] = people
    return result
