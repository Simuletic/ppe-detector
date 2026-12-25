# PPE Community benchmarks

**Configuration**  ·  RF-DETR Small PPE-04, 896-pixel padded RGB, PPE-08 worker rules. Same-class suppression at 0.50 IoU. Thresholds were chosen on separate development data and fixed before camera scoring. The detector and worker checks answer different questions.

## Real camera checks

Each count is a labelled appearance. The same people recur in consecutive frames.

| Test | Result | Interpretation |
| --- | ---: | --- |
| Warehouse, worn or bare | **122/125 (97.6%)** | 64 of 66 worn and 58 of 59 uncovered correct. Three unresolved. Three extra poses outside the denominator. |
| Gate, white hard hats | **16/16 (100% recall)** | Two workers over eight frames, no extra matching-area predictions. The gate camera pans. |
| Warehouse, hard-hat boxes | 51/66 (77.3% recall) | 15 misses, 17 extras, 75.0% precision. |
| Warehouse, bare-head boxes | 36/59 (61.0% recall) | 23 misses, 23 extras, 61.0% precision. |
| Gate, lime/yellow vests | 14/16 (87.5% recall) | Two misses, one unmatched prediction. 11 wearers confirmed. |
| Packing line, orange vests | 42/48 (87.5% recall) | Six misses, four unmatched predictions. 21 wearers confirmed. |
| Vest wearer across both views | **32/64 confirmed (50%)** | 18 uncertain associations and 14 without a unique worker match. |

The binary warehouse test used an estimated head point inside each annotated head region. A carried helmet counts as uncovered. Only one clear real carry was verified. One short 72-frame regression sequence cannot establish unseen-site accuracy. A separate cart check from the same warehouse found the worker bareheaded in ten of ten frames despite a loose helmet nearby.

A box must match one reference of its own class at intersection over union of 0.50 or higher. A tight shell box can fail to match an annotation covering the entire head. The vest check used 20 selected frames with known wearers in two review areas. It measures 56/64 vest detections and 32/64 confirmed wearers. It does not measure missing-vest sensitivity or site-wide precision. A separate out-of-scope conveyor check included a false missing-vest prediction on a red vest. Whole-shift false alerts and temporal persistence have not been established.

Sources include [Álvarez Sánchez and colleagues, ESALAB](https://data.mendeley.com/datasets/3gsccdgbjw/1) and [Vin07K PPE clips](https://www.kaggle.com/datasets/vin07k/ppe-datasets). Test sources were held out of training. The HD and [lower-resolution packing clips](https://github.com/Pratham-22/ppe-compliance/blob/main/data/videos/factory_floor_demo.mp4) cover the same moments. Do not combine their counts. No test video or identifiable camera frames ship here. The real scores are reported aggregates. The notebook independently runs the synthetic check below.

## Run nine synthetic scenes

These 42 labelled workers and 87 object labels were created after the released detector was trained. Both the train and validation folders of the earlier public sample contributed colour images to detector training. They must not be used as a blind benchmark for this checkpoint. The nine scenes helped develop placement rules and were used in separate experimental models. Treat the results as a diagnostic, especially for carries.

| Class | Labels | Found | Missed | Extra | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hard hat | 25 | 21 | 4 | 0 | 100% | 84% |
| Bare head | 20 | 15 | 5 | 2 | 88.2% | 75% |
| Vest | 25 | 23 | 2 | 9 | 71.9% | 92% |
| Torso without vest | 17 | 15 | 2 | 7 | 68.2% | 88.2% |

Match people one to one by descending worker-box IoU at 0.50, without using gear labels. Count unknown and missing predictions as unresolved. Three unlabelled helmet states are excluded. The CPU reference got 28/39 three-way helmet states right, with eight unresolved and three wrong. It linked 1/4 carried helmets. It got 23/42 vest states right, with 19 unresolved. There was one unmatched pose. These denominators and matching rules differ from the real warehouse binary check.

## Did mixed training help?

In a separate comparison each run started from the same general pretrained RF-DETR Small with a fresh head. We used one seed, 320 updates at 512 pixels, four samples per batch, the same validation procedure and 896-pixel inference. The pools contained 105 real views and 154 Simuletic colour scenes. The synthetic share is the sampling proportion.

| Real / synthetic | Validation mAP50 | Packing vests / 48 | Extra vest boxes | Warehouse hats / 66 | Warehouse status / 125 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 / 0 | 34.40% | 36 | 5 | 47 | 120 |
| 75 / 25 | 48.91% | 37 | 4 | 46 | 124 |
| 50 / 50 | 49.11% | 39 | 2 | 46 | 124 |

The 50/50 run improved four-class validation mAP50 by 14.71 percentage points. The 107 validation views include synthetic scenes. The 640 × 360 packing test improved by three vest detections, while warehouse hard hats fell by one. One run per mix does not establish a universal best ratio. The released detector used a different, longer training schedule.

Real data in this comparison included [Önal and Dandıl](https://data.mendeley.com/datasets/xjmtb22pff/1), [Intel's worker-zone sample](https://github.com/intel-iot-devkit/sample-videos) and the PPE v4 subset. See [training provenance](NOTICE.md).
