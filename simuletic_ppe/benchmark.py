# Copyright 2026 Simuletic. Research and testing only.
# SPDX-License-Identifier: LicenseRef-Simuletic-PPE-Community-1.0
"""Score original annotations directly against live model predictions."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from . import PPE
from .filter_ppe import overlap


def score_scene(truth, pred):
    # Confidence-ordered, one-to-one matches. Unmatched predictions still count.
    counts = Counter()
    refs = truth["objects"]
    unmatched = set(range(len(refs)))
    for ref in refs:
        counts[ref["label"], "labels"] += 1
    for d in sorted(pred["detections"], key=lambda x: -x["score"]):
        label = d["class"]
        iou, i = max(
            (
                (overlap(d["box_xyxy"], refs[j]["box_xyxy"]), j)
                for j in unmatched
                if refs[j]["label"] == label
            ),
            default=(0, None),
        )
        if iou >= 0.5:
            unmatched.remove(i)
            counts[label, "matched"] += 1
        else:
            counts[label, "extra"] += 1
    pairs = []
    if "workers" in pred:
        used = set()
        matches = {}
        # Worker boxes match by geometry alone, never by gear state.
        candidates = [
            (overlap(w["worker_xyxy"], p["box"]), i, j)
            for i, w in enumerate(truth["workers"])
            for j, p in enumerate(pred["people"])
        ]
        for iou, i, j in sorted(candidates, reverse=True):
            if iou >= 0.5 and i not in matches and j not in used:
                matches[i] = j
                used.add(j)
        for i, w in enumerate(truth["workers"]):
            observed = pred["workers"][matches[i]] if i in matches else {}
            row = {"scene": truth["file"], "worker": w["id"]}
            for kind in ("helmet", "vest"):
                target = w[kind]
                got = observed.get(kind, "unpaired")
                row[kind + "_reference"] = target
                row[kind + "_prediction"] = got
                if target == "unknown":
                    continue
                tag = "state_" + kind
                counts[tag, "labels"] += 1
                counts[tag, "correct"] += got == target
                counts[tag, "unresolved"] += got in ("unpaired", "unknown")
                if kind == "helmet" and target == "in_hand":
                    counts["carry", "labels"] += 1
                    counts["carry", "correct"] += got == "in_hand"
            pairs.append(row)
        counts["poses", "extra"] += len(pred["people"]) - len(used)
    return counts, pairs


def run(model, folder, out):
    folder = Path(folder)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    records = json.loads((folder / "labels.json").read_text())
    total = Counter()
    pairs = []
    with (out / "predictions.jsonl").open("w") as stream:
        for record in records:
            path = folder / record["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["hash"]:
                raise ValueError(f"Image hash mismatch for {path.name}")
            result = model(path)
            result["image"] = record["file"]
            stream.write(json.dumps(result) + "\n")
            counts, rows = score_scene(record, result)
            total.update(counts)
            pairs.extend(rows)
    report = {"scenes": len(records), "objects": {}}
    for key in ["hardhat", "no_hardhat", "vest", "no_vest"]:
        n, tp, fp = [total[key, k] for k in ["labels", "matched", "extra"]]
        report["objects"][key] = dict(
            labels=n,
            matched=tp,
            missed=n - tp,
            extra=fp,
            precision=round(tp / (tp + fp), 4) if tp + fp else None,
            recall=round(tp / n, 4) if n else None,
        )
    if pairs:
        report["placement"] = {
            k: {field: total[k, field] for field in ("labels", "correct", "unresolved")}
            for k in ["state_helmet", "state_vest"]
        }
        report["placement"]["carries"] = {
            "labels": total["carry", "labels"],
            "correct": total["carry", "correct"],
        }
        report["placement"]["unmatched_poses"] = total["poses", "extra"]
        with (out / "workers.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=pairs[0].keys())
            writer.writeheader()
            writer.writerows(pairs)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="benchmark")
    p.add_argument("--out", default="results")
    p.add_argument("--weights")
    p.add_argument("--pose")
    p.add_argument("--device", default="auto")
    p.add_argument("--boxes-only", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            run(
                PPE(args.weights, args.pose, args.device, args.boxes_only),
                args.data,
                args.out,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
