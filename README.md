# PPE Detection Model for Hard Hats & Safety Vests

**Is the hard hat on a head, in a hand or on the bench?** The worker in orange is carrying a helmet. A colleague is wearing one. The red one belongs to neither. PPE Community 1.0 uses RF-DETR Small and a separate pose check to link hard hats and safety vests to workers on colour CCTV images.

![Selected predictions in a synthetic factory scene](assets/cover.jpg)

[CCTV results](https://simuletic.com/models/ppe-detection-model#benchmarks) · [Test your camera](https://simuletic.com/guides/test-ppe-detection-on-cctv) · [Kaggle model](https://www.kaggle.com/models/simuletic/ppe-detector) · [Commercial licensing](https://simuletic.com/contact?topic=Model%20access&model=ppe-detection-model) · [Benchmark details](BENCHMARKS.md) · [Run the notebook](PPE-Community.ipynb) · [Simuletic synthetic PPE data](https://simuletic.com/datasets/cctv-ppe-compliance-detection-dataset)

**Noncommercial research and testing only.** Both Simuletic’s original code and the fine-tuned Community weights require a separate written licence for commercial use. An isolated internal technical evaluation is allowed under [the Community licence](LICENSE). Contact [contact@simuletic.com](mailto:contact@simuletic.com?subject=PPE%20commercial%20licensing) before a customer pilot, product integration or operational deployment. Tell us your camera angle, lighting, vest colours and target hardware. Please leave identifiable footage out of your first email. Pro is planned. It has no published performance claims.

## Try it on a frame

Use Python 3.12. Download this complete release with the weights, or clone the code and let it retrieve the detector from Hugging Face on first use. Read [the terms](LICENSE) and [component notices](NOTICE.md) first.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m simuletic_ppe benchmark/images/handover.png
```

When running directly from the complete model folder, add `--weights .` to avoid a remote model lookup. The placement step retrieves the official Torchvision COCO_V1 keypoint checkpoint on first use. Pass a local `--pose /path/to/keypoints.pth` to work offline. To use the detector alone without downloading pose weights, add `--boxes-only`. Use `--full` for evidence boxes, scores, keypoints and conflicts. The CLI writes one JSON record per image.

```python
from simuletic_ppe import PPE

check = PPE()   # or PPE(weights=".", pose="keypoints.pth") for local files
frame = check("benchmark/images/handover.png")
for worker in frame["workers"]:
    print(worker["person_index"], worker["helmet"], worker["vest"], worker["review_issues"])
```

In the CPU reference the foreground worker returns `in_hand` and `on`. The white helmet is worn by a different worker. The red spare belongs to neither. Try `benchmark/images/bay.png` next. The person in front is bareheaded, but the system misses the carried white helmet.

## Reproduce the synthetic benchmark

```bash
python -m simuletic_ppe.benchmark --device cpu --out results
python -m unittest tests.test_worker tests.test_brim.Brim
```

The benchmark runs inference on all nine included scenes. It writes predictions, worker-level results and counts. Use `--weights .` with the full package. The notebook runs the same code. For a strict dependency reference see [the tested versions](requirements-tested.txt). Small floating-point differences may change borderline detections.

| Evaluation | Result | Scope |
| --- | ---: | --- |
| Real warehouse helmet status | **122/125 correct (97.6%)** | Worn vs bare, 72 frames. Three unresolved. |
| Real gate helmet boxes | **16/16 found** | Two workers repeated across eight frames. |
| Real warehouse helmet boxes | 51/66 found | 77.3% recall, 75.0% precision. |
| Real yellow/lime and orange vest boxes | **56/64 found** | 87.5% recall, two camera views. |
| Real vests confirmed on the labelled wearer | 32/64 | 18 uncertain, 14 without a unique worker match. |
| Synthetic scenes | 21/25 hats, 23/25 vests | Four carries, one recognised. Development check. |

These are separate measures. People recur. Correct placement can coexist with poor box overlap. The original weights used mixed real and synthetic data. In separate matched-budget runs, 50% Simuletic synthetic data increased validation mAP50 from 34.40% to 49.11%. See [the full breakdown](BENCHMARKS.md) for misses, extra boxes and the camera where performance dropped.

## How to interpret a result

* The four RF-DETR Small classes are `hardhat`, `vest`, `no_hardhat` and `no_vest`. Use the included 896-pixel letterbox transform, thresholds and postprocessing. Raw detector output does not contain worker decisions.
* Pose-based matching reports `on_head`, `in_hand`, `no_helmet` or `unknown`, and vest `on`, `off` or `unknown`. A bare head with no helmet linked may still belong to a person carrying a missed helmet. The carry rule is experimental. A weak hint cannot change a confirmed state.
* A missing detection alone does not establish missing PPE. Missing poses can omit people altogether. IDs are local to one frame. Review unresolved cases manually.
* Initial scope is daytime colour CCTV and yellow, lime or orange vests. Other colours, night and thermal footage need separate testing. The model cannot verify fit, straps, fastening or certification. No automated safety or personnel decisions.

[Component attribution](NOTICE.md) · [Research terms](LICENSE) · [Talk to Simuletic](mailto:contact@simuletic.com)
