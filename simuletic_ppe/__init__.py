# Copyright 2026 Simuletic. Research and testing only.
# SPDX-License-Identifier: LicenseRef-Simuletic-PPE-Community-1.0
"""Simuletic PPE Community. See LICENSE before running."""

import os
from pathlib import Path

REPO = "Simuletic/ppe-detector"
POSE_URL = (
    "https://download.pytorch.org/models/keypointrcnn_resnet50_fpn_coco-fc266e95.pth"
)


def checkpoint(root=None):
    if root is not None:
        return Path(root)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            REPO,
            allow_patterns=[
                "config.json",
                "operating-point.json",
                "model.safetensors",
                "LICENSE",
                "NOTICE.md",
                "Apache-2.0.txt",
            ],
        )
    )


def pose_file():
    from tempfile import TemporaryDirectory

    import torch

    path = Path(torch.hub.get_dir()) / "checkpoints" / POSE_URL.split("/")[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            blob = Path(temp) / path.name
            torch.hub.download_url_to_file(
                POSE_URL,
                str(blob),
                hash_prefix="fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926",
            )
            os.replace(blob, path)
    return path


class PPE:
    """Load once, then call on each image. A missing pose cannot establish wear."""

    def __init__(self, weights=None, pose=None, device="auto", boxes_only=False):
        import json

        import cv2
        import torch

        from .review import setup, verify

        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else device
        )
        cv2.setNumThreads(1)
        self.root = checkpoint(weights)
        self.boxes_only = boxes_only
        if boxes_only:
            from .detect import RfDetrForObjectDetection

            self.cfg = json.loads((self.root / "operating-point.json").read_text())
            verify(
                self.root / "model.safetensors",
                "103ab46e6ee1da587b0ed2ea337240229ad31e0417f068719206cd4e929f4da4",
            )
            self.net = (
                RfDetrForObjectDetection.from_pretrained(
                    self.root, local_files_only=True, use_safetensors=True
                )
                .to(self.device)
                .eval()
            )
        else:
            self.models = setup(
                self.root, Path(pose) if pose else pose_file(), self.device
            )

    def __call__(self, image):
        if self.boxes_only:
            from .detect import predict

            return predict(self.net, image, self.cfg, self.device)
        from .review import extract
        from .worker import review

        result = extract(image, self.models, self.device)
        result["workers"] = review(result)
        return result
