# Copyright 2026 Simuletic. Research and testing only.
# SPDX-License-Identifier: LicenseRef-Simuletic-PPE-Community-1.0
"""Check one or more local RGB camera frames."""

import argparse
import json
from pathlib import Path

from . import PPE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument(
        "--weights",
        type=Path,
        help="Local directory. By default fetch from Hugging Face.",
    )
    parser.add_argument(
        "--pose", type=Path, help="Local Torchvision COCO_V1 keypoint checkpoint."
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--boxes-only",
        action="store_true",
        help="Skip pose estimation and worker assignment.",
    )
    parser.add_argument(
        "--full", action="store_true", help="Include all poses and evidence boxes."
    )
    args = parser.parse_args()
    model = PPE(args.weights, args.pose, args.device, args.boxes_only)
    for path in args.images:
        result = model(path)
        if not (args.full or args.boxes_only):
            result = {
                "image": path.name,
                "workers": [
                    {
                        k: w[k]
                        for k in (
                            "person_index",
                            "helmet",
                            "vest",
                            "review_issues",
                            "unresolved",
                        )
                    }
                    for w in result["workers"]
                ],
            }
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
