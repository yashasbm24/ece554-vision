# AI-Assisted Navigation Wearable — ECE 554 Computer Vision

**George Mason University · Fall 2026**  
**Team:** Hamza Abu Khalaf, Daniel Nicolas Leon, Yashas Belimogga Manjunath  
**Documentation consolidated:** December 13, 2026  
**Status:** Working research/classroom prototype; not a certified mobility or crossing-safety device.

This is a consolidated technical record of the personal computer-vision development, data preparation, evaluation, experimental pedestrian-signal features, model conversion, Raspberry Pi integration, hardware tests, results, failures, and remaining work. It supplements, rather than replaces, the two original repositories. The final hardware benchmark is a **team result**. Yashas's personal work is identified separately where evidence supports attribution.

> **Visual-evidence edition:** Two original validation images extracted from the final team presentation are included locally. The 42 published evaluation figures are embedded as external GitHub image references and require internet access. The 35 historical image entries in the ECE 554 Library folder were located, but their original image bytes could not be retrieved; their filenames and dates are recorded in Section 15. No replacement screenshots have been fabricated.

## Contents

1. [Project summary and results](#1-project-summary-and-results)
2. [Repositories and evidence](#2-repositories-and-evidence)
3. [Requirements and project evolution](#3-requirements-and-project-evolution)
4. [Model and data](#4-model-and-data)
5. [Personal workstation experiments](#5-personal-workstation-experiments)
6. [Pedestrian-signal and direction experiments](#6-pedestrian-signal-and-direction-experiments)
7. [Export and integration pipeline](#7-export-and-integration-pipeline)
8. [Pi hardware and firmware](#8-pi-hardware-and-firmware)
9. [Final evaluation and metrics](#9-final-evaluation-and-metrics)
10. [Hardware verification and full-system test](#10-hardware-verification-and-full-system-test)
11. [Reproduction and operating instructions](#11-reproduction-and-operating-instructions)
12. [File inventory](#12-file-inventory)
13. [Failures, limitations and next steps](#13-failures-limitations-and-next-steps)
14. [Evidence and reproducibility checklist](#14-evidence-and-reproducibility-checklist)
15. [Visual evidence gallery and screenshot inventory](#15-visual-evidence-gallery-and-screenshot-inventory)

## 1. Project summary and results

The project investigates an offline wearable that combines an RGB camera, object detection, ultrasonic ranging, vibration and spoken alerts to supplement existing navigation aids for visually impaired users. A single RGB detection identifies an object but does not provide a reliable physical distance; an ultrasonic sensor measures nearby reflecting surfaces but does not identify them. The prototype separates these responsibilities: **the sensor determines urgency; the camera provides object identity**. A Raspberry Pi 4 B hosts all computation without cloud inference.

The project began with stock YOLOv8n evaluation, expanded into video and live-camera tests, explored targeted fine-tuning and pedestrian signal recognition, then concentrated on an integrated low-latency edge prototype. Four exported configurations use the same stock COCO checkpoint, not a fine-tuned checkpoint.

| Headline result | Value |
|---|---|
| Personal workstation full COCO validation | 5,000 images; 36,335 annotated instances; mAP50 51.93%; mAP50–95 36.82% |
| Final Pi accuracy benchmark | 105 distinct COCO val2017 images; 54 represented classes; historical count 1,131 labeled instances |
| Separate INT8 calibration | 225 COCO train2017 images |
| Navigation classes | 9 (7 obstacles, 2 information-only) |
| FP32 640 Pi baseline | mAP50 49.73%; inference median 513 ms; detector throughput ~1.9 FPS |
| INT8 640 Pi demo configuration | mAP50 47.82%; inference median 198 ms; detector throughput ~4.7 FPS |
| INT8 320 fastest measured configuration | mAP50 37.07%; inference median 51 ms; detector throughput ~16.5 FPS |
| Nine-class mean AP50: FP32 640 → INT8 640 | 57.02% → 56.80% |
| Model size reduction at 640 | 12,841,236 → 3,642,886 bytes (~71.6% reduction) |
| Firmware logic unit tests | 19 passing, reported by team |
| Uncontrolled full-system run | 582 loop ticks; 198 paired; 384 unpaired; 30 seconds |
| Benchmark thermal observation | 46.7 °C; `get_throttled` = `0x0` |

The approximately 10.1× inference improvement, 8.7× capture-to-detections improvement and ~9.2× validation inference improvement describe different timing measurements. They are not interchangeable. The integrated demo deliberately used INT8 640 to preserve detection recall, rather than the fastest model.

## 2. Repositories and evidence

Both original GitHub repositories were located and inspected (README, directory tree and relevant source files). Links point to actual repositories, not guessed names.

| Repository | Purpose | Branch |
|---|---|---|
| [yashasbm24/ece554-vision](https://github.com/yashasbm24/ece554-vision) | Yashas's computer-vision development: evaluation, dataset YAMLs, fine-tuning experiment, live/video preview, export packaging, detection interface | `main` |
| [PreLabHomework/nav-wearable](https://github.com/PreLabHomework/nav-wearable) | Teammate/team Raspberry Pi integration: sensors, camera, haptics, audio, simulation, logs, four final models, evaluation results | `main` |

Inspected Git tree identifiers: personal `b0210a311bc9e98f771cc1678cfef1544e925934`; team `ac6c8df7ab297ecb9bf6759916878d9e023b7e4e`. These are **tree identifiers**, not commit hashes. Use `git rev-parse HEAD` on the actual checkout to capture a commit ID. Both trees were inspected on December 13, 2026. The team repository's `ml_pipeline/` incorporates the personal `evaluate_model.py`, `export_wearable.py` and `wearable.py` (same filenames and matching file sizes, consistent with the transfer of those scripts). The original transfer artifacts and working directories include files not committed to Git.

### 2.1 Direct source and result links

- Personal [README](https://github.com/yashasbm24/ece554-vision/blob/main/README.md), [subset selection record](https://github.com/yashasbm24/ece554-vision/blob/main/datasets/coco2017-val-subset/README.md), [evaluation script](https://github.com/yashasbm24/ece554-vision/blob/main/src/evaluate_model.py), [fine-tune script](https://github.com/yashasbm24/ece554-vision/blob/main/src/finetune_street.py), [live detector](https://github.com/yashasbm24/ece554-vision/blob/main/src/live_detect.py), [wearable detector](https://github.com/yashasbm24/ece554-vision/blob/main/src/wearable.py), [export script](https://github.com/yashasbm24/ece554-vision/blob/main/src/export_wearable.py), [packaging script](https://github.com/yashasbm24/ece554-vision/blob/main/src/pack_export.py).
- Team [README](https://github.com/PreLabHomework/nav-wearable/blob/main/README.md), [Pi runbook](https://github.com/PreLabHomework/nav-wearable/blob/main/docs/RUNBOOK.md), [ML export README](https://github.com/PreLabHomework/nav-wearable/blob/main/ml_pipeline/README.txt), [firmware entry point](https://github.com/PreLabHomework/nav-wearable/blob/main/main.py), [configuration](https://github.com/PreLabHomework/nav-wearable/blob/main/config.py), [shared interfaces](https://github.com/PreLabHomework/nav-wearable/blob/main/contracts.py).
- Team [results report](https://github.com/PreLabHomework/nav-wearable/blob/main/results/RESULTS.md), [full-precision aggregate CSV](https://github.com/PreLabHomework/nav-wearable/blob/main/results/summary_metrics.csv), [all 54 class metrics × 4 configurations (216 rows)](https://github.com/PreLabHomework/nav-wearable/blob/main/results/per_class_metrics_all_54.csv), [nine classes × 4 configurations (36 rows)](https://github.com/PreLabHomework/nav-wearable/blob/main/results/per_class_nine_classes.csv), [figures](https://github.com/PreLabHomework/nav-wearable/tree/main/results/figures), [four model files](https://github.com/PreLabHomework/nav-wearable/tree/main/models).

Other recovered evidence: `nav_wearable.pptx` (19 slides including speaker notes, Dec 3 final presentation); `Pasted text(1).txt` (workstation full validation terminal output and a checkpoint-loading traceback); project chats titled **Progress update** and **Connect Raspberry Pi WiFi**. The historical Pi archive `evaluation_results.tar.gz` is referenced in chat but its actual bytes were not available in the current workspace. The published CSVs and results report provide the final numbers. Historical personal replay JSON, local experiment variants and fine-tuned weights were not recovered; their reported values are marked accordingly below. No new physical tests or model training were performed while preparing this document.

### 2.2 Contributions

Yashas focused on the computer-vision and AI software side: pretrained detector baseline, target selection, COCO datasets, evaluation code, fine-tuning exploration, video/live inference, additional pedestrian-signal experiments, preparation of export bundles, model comparison and deployment/testing with teammates. The integration repository documents shared hardware, sensing, firmware, haptic/audio logic and team testing. The presentation lists all three authors. Individual authorship of every firmware function and hardware action is not established by the available evidence, so this README does not assign unsupported sole credit.

## 3. Requirements and project evolution

### 3.1 Intended functionality

- Recognize useful objects ahead in a camera feed and generate bounding boxes, confidence scores and class labels.
- Warn independently of object classification using measured range, including when the camera misses a nearby surface.
- Deliver urgency through four vibration patterns; convey object identity through audio.
- Keep computation local to the Pi, with no internet required during ordinary inference once models and dependencies are installed.
- Compare model size, detection accuracy, precision/recall, frame rate and delay under identical test conditions.
- Explore pedestrian walk/stop signal recognition, countdown digit extraction and whether a light applies to the direction of travel. These are **experimental extensions**, not verified capabilities of the deployed integrated firmware.

Road blockades, curbs, drop-offs, moving vehicle trajectories, traffic signal phase, crosswalk geometry and unrestricted object recognition are not fully supported by the nine-class model. A cane, guide dog or other established mobility support is still necessary. This prototype must not tell a user that crossing a street is safe.

### 3.2 Development timeline (reconstructed from dated project chats and artifacts)

| Period | Work and outcome |
|---|---|
| Nov 9–16 | Establish team scope; identify vision responsibilities; stock YOLOv8n baseline; select relevant objects; discuss improving accuracy and live demonstration. |
| November, baseline stage | Prepare COCO configuration and labels; evaluate CPU detector; create targeted validation subset and per-class metrics. |
| Nov 19, fine-tune exploration | Compare a target-enriched fine-tune experiment with pretrained metrics in historical notes. A later attempt to load the expected `best.pt` failed; final checkpoint provenance incomplete. |
| Nov 25–29 | Move from still-image evaluation to webcam and prerecorded video; investigate missed detections, central direction filtering, object/audio interface and model transfer bundles. |
| Nov 29–30 | Prototype traffic light color, white pedestrian walk symbol, orange hand and countdown readout on videos including `pitts1.mp4`; observe limited coverage and single-digit limitations. |
| Dec 1–3 | Connect to Pi device Thinker, configure user-level Python environment, test hardware, transfer scripts/models, run matched FP32/INT8 640/320 validation and replay tests, archive results. |
| Dec 3 | Final presentation records integrated prototype, results and demo command. |
| Dec 13 | Consolidate available evidence and inspect both published repositories. |

Dates reflect recovered records, not an exhaustive Git commit history.

## 4. Model and data

### 4.1 YOLOv8n

The nano variant of Ultralytics YOLOv8 is a one-stage anchor-free detector suitable for constrained hardware. It predicts localization and class scores in a single forward pass; preprocessing and non-maximum suppression turn candidates into a list of detections. The recorded fused workstation model summary: 72 layers, 3,151,904 parameters, 0 gradients at evaluation, 8.7 GFLOPs. At 640 input, the conventional head output is 84 values (4 box values and 80 class scores) over 8,400 candidates; 320 input has fewer spatial candidates. Exact tensor layout depends on the export backend. Neither filtering classes at inference nor quantization changes the model into a nine-class-trained checkpoint.

| YOLO COCO ID (zero-based) | Class | Use |
|---:|---|---|
| 0 | person | obstacle |
| 1 | bicycle | obstacle |
| 2 | car | obstacle |
| 9 | traffic light | information only |
| 11 | stop sign | information only |
| 13 | bench | obstacle |
| 16 | dog | obstacle |
| 24 | backpack | obstacle |
| 56 | chair | obstacle |

These are contiguous YOLO class IDs, not the original sparse COCO category IDs. Preserve all 80 class names and their ordering in dataset YAML files. The evaluation script explicitly checks model/dataset name agreement.

### 4.2 Dataset sources and splits

- COCO 2017: https://cocodataset.org/ (official dataset, photo-specific rights/terms: https://cocodataset.org/#termsofuse).
- Validation image mirror used for subset selection: https://huggingface.co/datasets/ariG23498/coco2017.
- YOLO-format labels: https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip.
- Original weights and tooling: https://github.com/ultralytics/ultralytics.

| Dataset partition | Images | Purpose | Notes |
|---|---:|---|---|
| Full COCO val2017 | 5,000 | Personal full baseline | 4,952 labeled/non-background images, 48 backgrounds, 0 corrupt; 36,335 instances; 80-class output |
| Target-enriched COCO val subset | 105 | Matched Pi accuracy tests | 54 classes represented; historical count 1,131 instances; not a random sample of all COCO |
| Target-enriched train2017 train split | 360 | Exploratory fine-tuning | 40 selected per target class, unique images |
| train2017 dev split | 90 | Exploratory checkpoint selection | 10 per target class, disjoint from training |
| train2017 calibration split | 225 | INT8 calibration | 25 per target class, disjoint from train/dev and val2017 |
| COCO photo replay | 9 still photos × 10 frames = 90 frames in source description | Demonstration and speed testing | 35 measured frames per final benchmark, after warm-up; not 35 independent scenes |
| `pitts1.mp4` | 824 frames in countdown experiment | Traffic/pedestrian signals | Source URL and exact recording metadata not recovered |

The full COCO validation set remains independent of the exploratory train2017 partitions. The 105-image subset is drawn from val2017, so its results must not be pooled with the full validation metrics as independent samples. Calibration is **not** gradient-based training. It is used to determine quantization ranges.

### 4.3 Targeted validation selection

The personal repository documents selection of 15 images per target category from the first mirrored validation shard, seed 554, followed by deduplication; all original labels retained. Images can contain several targets, so counts below overlap and must not be summed to obtain the number of unique photos.

| Class | Number of subset images containing class |
|---|---:|
| person | 64 |
| bicycle | 15 |
| car | 32 |
| traffic light | 16 |
| stop sign | 15 |
| bench | 17 |
| dog | 16 |
| backpack | 17 |
| chair | 16 |

Images and labels are external to the Git repository. The subset manifest/image IDs are not checked in, so exact reconstruction requires the original local subset (including the same mirror shard revision); the selection description alone does not guarantee identical images. The 105-image subset is deliberately enriched for the nine navigation categories and must not be represented as the standard 5,000-image COCO benchmark.

### 4.4 Dataset format

```text
datasets/
  coco/
    data.yaml
    images/train2017/*.jpg
    images/val2017/*.jpg
    labels/train2017/*.txt
    labels/val2017/*.txt
  coco2017-val-subset/
    README.md
    data.yaml
    images/val2017/*.jpg
    labels/val2017/*.txt
  street_sample/               # generated locally
    train.txt
    dev.txt
    calibration.txt
    train.yaml
    calibrate.yaml
```

Each YOLO label line contains `class_id center_x center_y width height` with normalized coordinates. Image and label stems must match. Edit the YAML `path` for the machine where the data actually resides. Keep original class IDs even when focusing on nine categories. Dataset image files, weights, outputs and environments are intentionally excluded from the personal Git repository; the team repository does include final exported models.

## 5. Personal workstation experiments

### 5.1 Windows development environment and full baseline

The historical terminal output identifies the workstation as AMD Ryzen 9 8940HX (CPU), Windows, Python 3.14.7, PyTorch 2.15.0+cpu and Ultralytics 8.4.212. Personal requirements pin Ultralytics 8.4.212 and PyYAML 6.0.3. The team presentation separately mentions a laptop i7-13620H, about 80 ms inference for FP32 640; this is a separate machine/test, not the personal full-val result.

Historical Windows command, executed from the project root:

```powershell
.\ece554\Scripts\python.exe .\src\evaluate_model.py --data datasets/coco/data.yaml --name coco_full_baseline
```

| Metric | Full-validation value |
|---|---:|
| Precision macro | 0.634095892751977 |
| Recall macro | 0.47480237003806175 |
| F1 macro | 0.527413304801742 |
| mAP50 | 0.5192563284219722 |
| mAP50–95 | 0.3681617523271599 |
| Preprocess ms/image | 0.19772256055148318 |
| Inference ms/image | 14.832997379964217 |
| Loss timing ms/image | 0.0011593402014113963 |
| Postprocess ms/image | 0.9957107802270911 |
| Validation progress | 5,000/5,000, 50.4 it/s, 1:39 reported |

Selected class rows recovered from the terminal output (rounded as originally printed):

| Class | Images | Instances | Precision | Recall | AP50 | AP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| person | 2693 | 10777 | .755 | .672 | .742 | .509 |
| bicycle | 149 | 314 | .690 | .392 | .455 | .262 |
| car | 535 | 1918 | .649 | .514 | .559 | .361 |
| traffic light | 191 | 634 | .644 | .344 | .405 | .209 |
| stop sign | 69 | 75 | .696 | .640 | .689 | .626 |
| bench | 235 | 411 | .566 | .255 | .292 | .191 |
| chair | 580 | 1771 | .582 | .339 | .400 | .254 |

Full raw workstation per-class CSV is not available in this documentation session. These are recovered rows, not a claim that other classes were absent. Traffic light recall of 34.4% and AP50 of 40.5% motivate additional signal-specific work. Bench and chair recall are also limited.

### 5.2 Evaluation implementation

`src/evaluate_model.py` accepts `--model` (default `models/yolov8n.pt`), required `--data`, `--split` (`val` or `test`, default `val`), `--imgsz` (640), `--device` (`cpu`) and `--name` (`evaluation`). It loads YAML with UTF-8 BOM support, checks that class names match, calls `model.val()` with batch=1, workers=0, plots=True, confidence floor 0.001 and a named output directory. It iterates the represented class IDs and exports per-class precision, recall, F1, AP50 and AP50–95. It stops when no evaluable classes exist. `metrics.json` stores model, dataset, split, size, macro values, timing breakdown and F1 definition. Ultralytics may append a suffix to duplicate run names.

The 0.001 evaluation confidence floor is not the wearable operating threshold. It allows PR curves to be estimated across many scores. Validation precision/recall are measured at Ultralytics' selected best-F1 operating point (IoU 0.5); individual class F1 values are averaged. AP is area under a precision-recall curve; mAP averages AP across represented classes. AP50 requires IoU ≥ 0.50; AP50–95 averages over IoUs 0.50 to 0.95 in 0.05 steps. IoU is the intersection area divided by union area of predicted and ground-truth boxes. Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2PR/(P+R). Mean per-class F1 is not necessarily the harmonic mean of the macro precision and recall.

### 5.3 Fine-tuning experiment and checkpoint failure

`src/finetune_street.py` implements target-enriched sample selection and CPU fine-tuning. It opens the label ZIP instead of separately scanning roughly 117,000 train files, shuffles sorted label members using `random.Random(554)`, collects up to 520 candidate image IDs per target class, then chooses unique, non-overlapping 40 train/10 dev/25 calibration images per class. It verifies that the selected images exist, writes text manifests, and preserves the 80-class label map. Missing training images raise `FileNotFoundError`.

| Training setting | Value in committed script |
|---|---|
| Initial checkpoint | `models/yolov8n.pt` |
| Epochs | 4 (CLI configurable) |
| Input | 640 |
| Batch | 4 |
| Device/workers | CPU / 0 |
| Frozen layers | 10 |
| Optimizer | AdamW |
| Initial LR | 0.0001 |
| Warmup epochs | 0 |
| Mosaic | 0 |
| AMP | False |
| Seed | 554 |
| Plots | False |
| Run name | `street_finetune` |

```powershell
.\ece554\Scripts\python.exe src/finetune_street.py
.\ece554\Scripts\python.exe src/evaluate_model.py --model outputs/street_finetune/weights/best.pt --data datasets/coco/data.yaml --name coco_after_finetuning
```

A Nov 19 historical comparison reported the following nine-class figures, but original paired CSVs/checkpoint and run configuration are not available here. Treat these as historical experimental observations only; not independently verified final results.

| Nine-class metric | Pretrained (historical) | Fine-tuned (historical) | Change |
|---|---:|---:|---:|
| mAP50–95 | 34.49% | 33.24% | −1.25 pp |
| Recall | 44.56% | 47.54% | +2.98 pp |
| F1 | 51.02% | 49.28% | −1.74 pp |

The reported recall gain does not establish an overall accuracy improvement. A subsequently recorded full evaluation command failed during loading of `outputs\street_finetune\weights\best.pt` in Ultralytics checkpoint loading. The complete exception and working fine-tuned checkpoint were not recovered; the historical project record notes the expected `best.pt` was missing. Check for incremented run folders (`street_finetune2`, etc.), completed training, and a real weights file before retrying. Do not replace missing weights silently with stock weights and label the output fine-tuned. Final Pi exports explicitly used stock `yolov8n.pt`.

### 5.4 Video and live detector

The checked-in `src/live_detect.py` is a minimal OpenCV preview. It accepts `--source` (default `0`), opens a webcam or video path, filters nine classes, uses 640 pixels, confidence 0.25, CPU and `rect=False`, renders `result.plot()`, loops video on EOF, supports Space to pause and Q/Escape to quit, and releases capture/window resources. It checks for missing input and camera-open failures. The code in Git accepts only `--source`; later local signal/direction versions are not present in that snapshot.

```powershell
.\ece554\Scripts\python.exe src/live_detect.py --source 0
.\ece554\Scripts\python.exe src/live_detect.py --source inputs/videos/pitts1.mp4
.\ece554\Scripts\python.exe src/wearable.py --model models/yolov8n.pt --source inputs/videos/coco_photo_replay.mp4 --output outputs/replay_demo --save-video
```

`wearable.py` provides a more useful detector contract for the teammate's firmware. It verifies that all nine classes exist, writes one JSON object per frame (`detections.jsonl`), optionally renders `annotated.mp4` and produces `benchmark.json`. It supports `--model`, `--source`, required `--output`, `--imgsz`, `--conf` (0.25), `--warmup` (5), `--frames`, `--save-video`, `--speak`, `--audio-dir`. The output JSONL is opened in exclusive creation mode; use a fresh output directory on every run. It fails if there are no frames after warm-up.

Example schema (illustrative, not an actual measurement):

```json
{"frame":0,"capture_time_ms":0.0,"width":640,"height":480,"detections":[{"class":"person","confidence":0.8,"box":[210,80,430,460]}]}
```

Boxes are pixel `(left,top,right,bottom)` in this script. Speech selects the highest-confidence detection whose box crosses the image midpoint, with a three-second gap. Windows uses recorded WAV clips with `winsound`; Linux uses `aplay` or `espeak-ng`/`espeak`. This speech rule is simpler than the final firmware's range pairing. It does not establish object distance or direction of travel.

`benchmark.json` fields: model, model_bytes, source, platform, machine, input_size, confidence, frames, warmup, measured_frames, median_inference_ms, median_capture_to_detections_ms, scope. Frame timing includes capture/decode, prediction and preparing detections; excludes logging, rendering and physical alert delay. The source replay consists of nine COCO photos held for ten frames each. The final measured subset used 35 frames, not a documented full 90-frame run.

Historical local artifacts referenced in project chats: `outputs/wearable_comparison.csv`, `outputs/wearable_selected_replay/benchmark.json`, `wearable_export_kit.zip`, `wearable_multiclass_kit.zip`, `wearable_direction_kit.zip`. The exact contents and local per-version timings could not be recovered. The team's final replay and scripts are available in `ml_pipeline/`.

## 6. Pedestrian-signal and direction experiments

This was a separate line of personal exploratory work, motivated by the fact that the COCO `traffic light` label says only that a signal is present. A navigation assistant would also need to know what indication is being displayed, which crossing it controls, whether it is visible, and the time remaining. A white walking person, an orange/red hand and countdown numbers are distinct from vehicle red/yellow/green lights. A flashing hand with a countdown is a clearance interval, not authorization to start crossing; a countdown must never be treated as a general “go” instruction.

Recovered historical observations:

| Experiment | Recorded observation | Evidence limitation |
|---|---|---|
| Vehicle light state | A red lamp was recognized in a traffic clip | No labeled test set, confusion matrix or measured precision/recall recovered |
| Pedestrian symbol on `pitts1` | 6 white-walking-person detections, 19 orange-hand detections, 195 unreadable | Counts in a historical run; 220 reported outcomes, not a complete 824-frame result; counting unit and threshold not fully documented |
| Countdown on `pitts1.mp4` | Processed all 824 frames; reported digits on 13 frames; values 22, 21, 17, 15; eight visual checks matched | 13/824 ≈ 1.58% of all frames reported a value; number of frames containing a readable countdown unknown; not an accuracy or recall estimate |
| Single-digit countdown | Not supported in the recovered experiment | Requires additional implementation and labeled evaluation |
| Direction filtering | Explored selecting lights relevant to travel direction rather than every visible light | No validated camera pose, crosswalk-to-signal association, heading or lane matching results recovered |

Historical local command involved a lower confidence setting:

```powershell
.\ece554\Scripts\python.exe .\src\live_detect.py --source .\inputs\videos\pitts1.mp4 --conf 0.18
```

**Version warning:** this command belongs to a local experimental revision. The currently committed `live_detect.py` does not define `--conf`, state classification or digit recognition. Do not run the historical command against the public snapshot expecting those features. The algorithms and intermediate outputs of those uncommitted versions were not recovered sufficiently to specify exact color thresholds, OCR method or crop geometry. The committed team firmware announces `traffic light` as a generic information class, not its color/state or countdown. Its center-cone pairing applies to obstacle classes; it does not validate which signal governs a crossing.

A safe future design would detect the signal housing and crosswalk, associate the signal to the user's intended path using geometry/heading, classify symbols and digits on a high-resolution crop, track predictions over time, reject low-confidence/conflicting states, and announce only descriptive information with explicit uncertainty. Evaluate with ground-truth frame labels and separate held-out intersections; report per-state precision/recall, false-walk rate, digit exact match, temporal stability, direction association accuracy, abstention coverage and latency. No crossing decision should be based on this unvalidated model.

## 7. Export and integration pipeline

### 7.1 Why INT8 and reduced resolution

FP32 uses 32-bit floating-point representations. Post-training INT8 uses 8-bit quantized representations for supported tensors/operators: `real ≈ scale × (q − zero_point)`. Calibration provides representative activations to estimate scales and zero points. This reduces model size and can accelerate supported CPU operators; not every operator is guaranteed to use integer arithmetic. Reducing input size from 640×640 (409,600 pixels) to 320×320 (102,400 pixels) also cuts the input pixel count by 75%, but sacrifices detail for small/distant objects.

Final controlled export used the same stock YOLOv8n source checkpoint for all four artifacts. Linux x86-64 with Python 3.12 and `ultralytics[export-litert]==8.4.212` was used because the project's LiteRT export path was not supported on Windows. A separate team helper `quantize_int8.py` documents an earlier Linux experiment using Ultralytics 8.4.218; it is not the provenance of the final matched model bundle. The helper's older “not yet run on Pi” comment is superseded by the final evaluation results.

### 7.2 Packaging and conversion

`src/pack_export.py` reads the generated calibration manifest, copies the chosen weights into ZIP as `wearable.pt`, bundles calibration JPEGs and corresponding labels, export/evaluate/wearable scripts, a replay named `replay.mp4`, nine audio clips under `models/alerts`, and instructions. ZIP uses exclusive creation. The final team `ml_pipeline/README.txt` explicitly identifies `yolov8n.pt` from `models` as the source checkpoint.

```powershell
.\ece554\Scripts\python.exe src/pack_export.py --model models/yolov8n.pt --output wearable_export_kit.zip
```

On x86-64 Linux (with original export kit extracted):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'ultralytics[export-litert]==8.4.212'
python export_wearable.py --imgsz 640
python export_wearable.py --imgsz 320
```

`export_wearable.py` validates that calibration JPEGs exist, copies the input checkpoint to temporary `wearable.pt`, generates calibration YAML, calls `YOLO.export(format="litert", imgsz=size, batch=1, device="cpu")` for FP32 and with `quantize=8,data=...` for INT8, smoke-tests each resulting backend on a calibration image, publishes named `.tflite` files to `exports/` and prints byte sizes. The Git team repo already contains these outputs, so running inference does not require exporting again. Exact calibration images and original exporter environment lockfile must be recovered to reproduce identical binaries.

### 7.3 Final model inventory (actual Git tree sizes)

| Model file in team repo `models/` | Bytes | Decimal MB |
|---|---:|---:|
| `wearable_fp32_640.tflite` | 12,841,236 | 12.841 |
| `wearable_int8_640.tflite` | 3,642,886 | 3.643 |
| `wearable_fp32_320.tflite` | 12,765,637 | 12.766 |
| `wearable_int8_320.tflite` | 3,567,288 | 3.567 |

At 640: 3.525× size ratio, 71.63% reduction. Across baseline FP32 640 and fastest INT8 320: 3.600× size ratio, 72.22% reduction. The presentation's rounded 12.8 MB vs 3.6 MB corresponds to approximately 3.5–3.6× smaller.

## 8. Pi hardware and firmware

### 8.1 Hardware and environment

| Component | Description |
|---|---|
| Compute | Raspberry Pi 4 Model B, CPU-only, approximately 3.7 GB reported usable RAM |
| Camera | Camera Module 3 (imx708), 640×480 acquisition through Picamera2, 66° horizontal FOV setting |
| Range | HC-SR04P-style ultrasonic module, nominal configured 2–400 cm; 3.3 V supply used in team prototype |
| Haptic | 5 V vibration module with PWM input; GPIO18 |
| Audio | Nine recorded class WAVs, `aplay`, wired headphones; optional espeak fallback / Bluetooth audio selection |
| OS | Raspberry Pi OS based on Debian 13, Python 3.13, 64-bit aarch64 |
| Access | Raspberry Pi Connect remote shell, device `Thinker`, shell account `dleon`; project `~/nav-wearable`, venv `~/navenv` |

No login passwords, access tokens or Wi-Fi credentials are included. Device name and username are historical setup details, not permission to access the system.

### 8.2 Wiring documented by team

| Signal | BCM | Physical pin |
|---|---:|---:|
| Ultrasonic TRIG | 23 | 16 |
| Ultrasonic ECHO | 24 | 18 |
| Ultrasonic VCC | — | 1 (3.3 V) |
| Ultrasonic GND | — | 6 |
| Vibration IN | 18 | 12 |
| Vibration VCC | — | 2 (5 V) |
| Vibration GND | — | 14 |

The team used a 3.3 V-compatible ultrasonic module to avoid feeding a 5 V ECHO into a 3.3 V GPIO. Verify the exact sensor's datasheet and use suitable level shifting for any 5 V output; do not assume a different HC-SR04 variant will operate correctly at 3.3 V. The motor must be a suitable driver/module rather than a bare motor connected to a GPIO; check current and module input ratings. Disconnect power before rewiring. Camera and ultrasonic transducer must be mounted facing the same direction; prototype was loosely wired. The camera ribbon connects to the camera port; confirm orientation for the actual board.

### 8.3 Architecture and flow

```mermaid
flowchart LR
  CAM[Camera Module 3] --> DET[Detector worker / YOLOv8n]
  DET --> LATEST[Latest detections]
  US[Ultrasonic sensor] --> DIST[Smoothed distance]
  DIST --> PAIR[Pairing + 20 Hz control loop]
  LATEST --> PAIR
  PAIR --> Z[Zone tracker]
  Z --> VIB[Vibration]
  PAIR --> AUD[Audio policy]
  Z --> AUD
  AUD --> WAV[Recorded class clip]
  PAIR --> LOG[CSV event log]
  Z --> LOG
  AUD --> LOG
```

At startup `main.py` constructs the hardware (or simulated adapters), starts the detector worker and opens an event log. The detector worker acquires an image and capture timestamp, runs YOLO, normalizes boxes to 0–1, and publishes a lock-protected newest result with a frame counter and elapsed inference/prediction time. The loop at nominal 20 Hz (50 ms period) reads the latest smoothed distance, fetches the latest available detections without waiting for a new inference, pairs detections and range, updates zone, drives haptic output, decides whether to announce, logs metrics and sleeps for the remaining period. On exit it closes haptic, detector, sensor and logger. A slower detector should not block a sensor warning, but this is a best-effort Python/Linux loop, not a hard real-time safety guarantee.

### 8.4 Interface contracts

`contracts.py` defines `Zone` integer enum (SILENT=0, SLOW=1, FAST=2, STOP=3), immutable `Detection(cls,conf,box,t)` (normalized box coordinates; monotonic capture time), `DistanceReading(cm,t)` (`None` means no valid echo), and `Paired(cls,conf,distance_cm,paired,aside,info)`. `aside` stores `(class,left/right)` tuples; `info` contains information-only categories. The standalone personal JSON uses pixel coordinates; the integrated firmware normalizes them before pairing. That distinction matters when swapping detector implementations.

### 8.5 Sensor, pairing and zones

`gpiozero.DistanceSensor` averages a queue of five samples; `sensor.py` converts meters to centimeters. It treats values below 2 cm and at or above 99.5% of the configured 400 cm maximum (~398 cm) as invalid/no echo. The adapter timestamps the read at the time it returns, not necessarily the physical acquisition of every background sample.

The obstacle band is computed from geometry:

```text
half_width = tan(cone_half_angle)/(2 × tan(horizontal_FOV/2))
center_band = (0.5 − half_width, 0.5 + half_width)
```

For configured 66° FOV and ±10° cone, the band is approximately `[0.364, 0.636]` of normalized frame width (about x=233–407 for a 640-pixel frame). The code tests positive overlap between a box and this band, not necessarily that its center lies inside the band. Keep detections with confidence ≥0.35 and age ≤1.0 s. Ignore stale range older than 0.3 s. Among obstacles overlapping the band, choose largest bounding-box area, then higher confidence to break ties. Off-band obstacles are listed left/right. If no matching object, distance alone still sets urgency. Traffic light and stop sign detections go into the separate info list. This is a heuristic, not calibrated 3D sensor fusion; a large far object can be selected instead of a near small one. The code can mark a camera object paired even when distance is `None` (it is geometrically in-band), so the flag does not itself prove a valid range match.

| Setting | Value |
|---|---|
| Detector prediction confidence (`YoloBackend`) | 0.25 |
| Detector IoU/NMS threshold | 0.45 |
| Pairing/announcement minimum confidence | 0.35 |
| FOV / cone half-angle | 66° / 10° (cone placeholder) |
| Detection freshness / distance freshness | 1.0 s / 0.3 s |
| Sensor sample queue | 5 |
| Zone hysteresis | 10 cm |
| Missing echo hold | 0.5 s |
| Class scaling | 1.0 for every class |
| Loop target | 20 Hz |

| Raw zone | Distance | Vibration pattern |
|---|---|---|
| STOP | ≤75 cm | solid |
| FAST | >75–150 cm | 0.10 s on, 0.25 s off |
| SLOW | >150–300 cm | 0.15 s on, 0.85 s off |
| SILENT | >300 cm | off |

Escalation is immediate; relaxation requires crossing the zone boundary by another 10 cm (scaled by class scale). Example: after STOP, a valid 80 cm reading keeps STOP; beyond 85 cm, the zone can decrease. An absent echo retains the current zone for up to 0.5 s, then falls silent. Falling silent on persistent invalid sensor data is a safety limitation, not evidence of a clear path. Zone edges, cone angle and pulse timing are initial design settings, not human-validated thresholds.

### 8.6 Audio behavior

`audio.py` builds messages based on zone/name/distance, e.g. `Stop, person`, `Obstacle ahead, 1.2 meters` or `traffic light ahead`. It gates repeated same messages for 3 s and different ones for 1 s, with escalation bypassing the latter; info-only messages have an 8 s per-class cooldown and are considered only in SILENT. The default `AplaySpeaker` maps a generated message to one of nine prerecorded class WAVs and actually plays only the class name. It does not speak generic obstacle-only messages without a class, nor the distance or word STOP; those semantics are conveyed by haptics. `EspeakSpeaker` can speak full messages if installed. Busy non-interrupting clips may be skipped. A logged audio text is therefore not proof that the entire sentence was physically audible. Nine clips are in `ml_pipeline/alerts/` with underscore naming for multiword classes.

### 8.7 Logging and simulation

`logger.py` writes `logs/<timestamp>/events.csv` plus `meta.json` (model tag, mode, model, size, zone configuration, loop settings). The actual code uses timestamped folders, not model-tag folder names; the model tag is inside metadata/CSV. Temperature and throttle flags are polled with a cached reading approximately every 2 s. Logging/OS calls can add jitter; `loop_ms` is computed before writing the log, so it excludes logging and sleep.

| # | CSV column | Meaning |
|---:|---|---|
| 1 | `t_wall` | wall-clock timestamp |
| 2 | `t_mono_s` | elapsed monotonic seconds |
| 3 | `frame_id` | newest detector frame counter (may repeat across ticks) |
| 4 | `model_tag` | configuration label |
| 5 | `distance_cm` | smoothed range or blank |
| 6 | `paired` | geometry match flag, 0/1 |
| 7 | `det_cls` | matched object class or blank |
| 8 | `det_conf` | matched object confidence |
| 9 | `aside` | pipe-separated class:side entries |
| 10 | `info` | pipe-separated information classes |
| 11 | `zone` | numeric urgency |
| 12 | `zone_name` | urgency label |
| 13 | `audio_text` | selected announcement |
| 14 | `detect_ms` | latest detector call elapsed time |
| 15 | `loop_ms` | control logic duration before log |
| 16 | `temp_c` | cached CPU temperature |
| 17 | `throttled` | cached Pi throttle flag |

`sim.py` supplies simulated sensors, detections, printed haptics and audio to exercise the same logic without hardware. `tests/test_logic.py` contains 19 reported passing tests covering zone thresholds, hysteresis, pairing and audio policy. A threading naming collision (`Thread._stop`) was identified during development and addressed by using `_halt` event in the detector worker. This is a team-reported test count; tests were not rerun in this documentation session.

## 9. Final evaluation and metrics

### 9.1 Experimental protocol

All four model variants were evaluated on the Raspberry Pi 4 CPU using the same 105-image COCO val2017 subset and `evaluate_model.py`. The 54 classes actually represented in this subset are the denominator for overall macro metrics. The nine-class summary is an unweighted mean over the nine relevant rows extracted from the same validation results. It is not a separately trained detector or an evaluation of the full integrated alert system. Calibration used 225 separate train2017 images. One run per model was recorded; no confidence intervals or repeated-run variance were measured.

### 9.2 Overall detection metrics (54 classes)

These values are from the published team `results/summary_metrics.csv`. Metrics are decimal fractions; 0.497325 corresponds to 49.7325%. All timings in this table are from the validation run, not the replay medians.

| Model | Precision | Recall | Macro F1 | mAP50 | mAP50–95 | Inference ms/image | Detector ms/image | Est. detector FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 640 | .664303 | .433174 | .426554 | .497325 | .359901 | 480.657 | 505.709 | 1.977 |
| INT8 640 | .645627 | .422347 | .408189 | .478176 | .346608 | 201.542 | 224.382 | 4.457 |
| FP32 320 | .719284 | .303676 | .330651 | .381593 | .275617 | 119.477 | 126.594 | 7.899 |
| INT8 320 | .657919 | .296391 | .316004 | .370722 | .268197 | 52.250 | 59.201 | 16.892 |

Interpretation:

- INT8 at 640 loses 1.915 percentage points mAP50 and 1.329 pp mAP50–95 relative to FP32 at 640; recall decreases by 1.083 pp.
- INT8 at 320 loses 1.087 pp mAP50 relative to FP32 at 320.
- Reducing FP32 input from 640 to 320 loses 11.573 pp mAP50 and 12.950 pp recall; precision increases by 5.498 pp. Higher precision alone does not mean a better navigation detector: many more objects are missed.
- Fastest INT8 320 versus baseline FP32 640 loses 12.660 pp mAP50, 9.170 pp mAP50–95 and 13.678 pp recall. Validation inference is 480.657/52.250 ≈ 9.20× faster; estimated detector throughput increases about 8.54×.
- Differences around one percentage point should be treated cautiously given the small subset and single run. Statistical significance was not established.

### 9.3 Navigation-only macro metrics (nine classes)

| Model | Precision | Recall | Macro F1 | Mean AP50 | Mean AP50–95 |
|---|---:|---:|---:|---:|---:|
| FP32 640 | .712976 | .501757 | .563497 | .570174 | .393929 |
| INT8 640 | .677791 | .503074 | .552826 | .567982 | .388066 |
| FP32 320 | .697662 | .328669 | .429799 | .422562 | .291295 |
| INT8 320 | .664737 | .339841 | .437391 | .424961 | .290985 |

Quantization at 640 changes nine-class mean AP50 by only −0.219 pp and recall by +0.132 pp, while macro F1 falls 1.067 pp. The recall difference is too small to claim a reliable improvement. INT8 at 320 reduces mean AP50 by 14.302 pp and recall by 16.323 pp versus INT8 640. This is the major reason the team used INT8 640 for the demo.

### 9.4 Per-class AP50 comparison

| Class | FP32 640 | INT8 640 | FP32 320 | INT8 320 |
|---|---:|---:|---:|---:|
| Person | .666405 | .671384 | .484605 | .477259 |
| Chair | .281878 | .251420 | .279567 | .268617 |
| Bicycle | .618235 | .621709 | .442642 | .430449 |
| Car | .646217 | .634561 | .371955 | .382875 |
| Dog | .859472 | .849589 | .753479 | .746064 |
| Bench | .420451 | .413871 | .372931 | .367342 |
| Backpack | .168901 | .190758 | .042266 | .050796 |
| Traffic light | .678768 | .660219 | .412146 | .446874 |
| Stop sign | .791239 | .818325 | .643469 | .654374 |
| **Mean** | **.570174** | **.567982** | **.422562** | **.424961** |

### 9.5 Complete nine-class precision, recall, F1 and AP results (36 rows)

The following table retains six decimal places from the team CSV. The full precision raw values remain available in the linked source. For every other represented COCO class, use the [216-row all-class CSV](https://github.com/PreLabHomework/nav-wearable/blob/main/results/per_class_metrics_all_54.csv). No unsupported zero scores have been assigned to the 26 COCO classes not represented in the subset.

| Model | ID | Class | Precision | Recall | F1 | AP50 | AP50–95 |
|---|---:|---|---:|---:|---:|---:|---:|
| FP32 640 | 0 | person | .703887 | .618132 | .658228 | .666405 | .424734 |
| FP32 640 | 1 | bicycle | .840754 | .530612 | .650613 | .618235 | .322749 |
| FP32 640 | 2 | car | .703504 | .605263 | .650697 | .646217 | .418625 |
| FP32 640 | 9 | traffic light | .691447 | .641509 | .665543 | .678768 | .382952 |
| FP32 640 | 11 | stop sign | .806625 | .600000 | .688137 | .791239 | .684800 |
| FP32 640 | 13 | bench | .823108 | .357995 | .498972 | .420451 | .278083 |
| FP32 640 | 16 | dog | .824308 | .842105 | .833111 | .859472 | .768938 |
| FP32 640 | 24 | backpack | .531498 | .034483 | .064764 | .168901 | .089023 |
| FP32 640 | 56 | chair | .491649 | .285714 | .361404 | .281878 | .175461 |
| INT8 640 | 0 | person | .677489 | .640590 | .658523 | .671384 | .426742 |
| INT8 640 | 1 | bicycle | .703014 | .531425 | .605294 | .621709 | .315861 |
| INT8 640 | 2 | car | .664486 | .590694 | .625421 | .634561 | .405257 |
| INT8 640 | 9 | traffic light | .651705 | .622642 | .636842 | .660219 | .385431 |
| INT8 640 | 11 | stop sign | .859229 | .600000 | .706589 | .818325 | .691644 |
| INT8 640 | 13 | bench | .778186 | .333333 | .466740 | .413871 | .257237 |
| INT8 640 | 16 | dog | .765054 | .894737 | .824829 | .849589 | .744984 |
| INT8 640 | 24 | backpack | .520831 | .076149 | .132871 | .190758 | .111888 |
| INT8 640 | 56 | chair | .480124 | .238095 | .318330 | .251420 | .153550 |
| FP32 320 | 0 | person | .768118 | .392857 | .519840 | .484605 | .270702 |
| FP32 320 | 1 | bicycle | .836058 | .312462 | .454909 | .442642 | .245104 |
| FP32 320 | 2 | car | .576008 | .309872 | .402964 | .371955 | .219247 |
| FP32 320 | 9 | traffic light | .679658 | .320270 | .435379 | .412146 | .191344 |
| FP32 320 | 11 | stop sign | .865341 | .600000 | .708647 | .643469 | .561035 |
| FP32 320 | 13 | bench | .872365 | .256410 | .396329 | .372931 | .239562 |
| FP32 320 | 16 | dog | .736456 | .588809 | .654408 | .753479 | .682895 |
| FP32 320 | 24 | backpack | .300995 | .034483 | .061877 | .042266 | .030492 |
| FP32 320 | 56 | chair | .643956 | .142857 | .233839 | .279567 | .181277 |
| INT8 320 | 0 | person | .711735 | .393418 | .506734 | .477259 | .261146 |
| INT8 320 | 1 | bicycle | .806250 | .339923 | .478223 | .430449 | .250456 |
| INT8 320 | 2 | car | .589895 | .333333 | .425965 | .382875 | .213376 |
| INT8 320 | 9 | traffic light | .636314 | .377358 | .473759 | .446874 | .199876 |
| INT8 320 | 11 | stop sign | .922736 | .533333 | .675965 | .654374 | .576566 |
| INT8 320 | 13 | bench | .731881 | .256410 | .379770 | .367342 | .228484 |
| INT8 320 | 16 | dog | .752044 | .631579 | .686567 | .746064 | .681345 |
| INT8 320 | 24 | backpack | .257497 | .034483 | .060821 | .050796 | .032657 |
| INT8 320 | 56 | chair | .574280 | .158730 | .248716 | .268617 | .174957 |

### 9.6 Replay latency and throughput

Separate from validation: median measurements on the same replay video, 35 measured frames per model, one run each. No throttling reported (`0x0`); temperature 46.7 °C. Detector FPS is approximately `1000/capture_to_detections_ms`, not `1000/inference_ms` and not the 20 Hz sensor/control loop.

| Model | File size rounded | Median inference | Median capture-to-detections | Approx. FPS |
|---|---:|---:|---:|---:|
| FP32 640 | 12.8 MB | 513 ms | 531 ms | 1.9 |
| INT8 640 | 3.6 MB | 198 ms | 213 ms | 4.7 |
| FP32 320 | 12.8 MB | 109 ms | 119 ms | 8.4 |
| INT8 320 | 3.6 MB | 51 ms | 61 ms | 16.5 |

| Comparison | Inference speed ratio | Capture-to-detections speed ratio |
|---|---:|---:|
| FP32 640 → INT8 640 | 2.59× | 2.49× |
| FP32 320 → INT8 320 | 2.14× | 1.95× |
| FP32 640 → FP32 320 | 4.71× | 4.46× |
| INT8 640 → INT8 320 | 3.88× | 3.49× |
| FP32 640 → INT8 320 | 10.06× | 8.70× |

The “~9× faster” figure in résumé summaries is consistent with the validation inference ratio or approximate capture-to-detections improvement. The final presentation's “~10× faster” refers specifically to median inference. The measured 35-frame sample is too short for a robust sustained p95/p99 latency conclusion. Capture-to-detections excludes rendering, logging, motor actuation and user reaction. The integrated camera loop has different overhead, so these numbers should not be described as measured live-camera-to-haptic delay.

### 9.7 Error analysis and visual evidence

The team results document backpack/handbag confusion, unmatched person and car predictions, and increased missed cars and traffic lights at 320 px. Backpack recall is 3.45% for FP32 640 and 7.61% for INT8 640; chair recall is 23.81% for INT8 640. Dog and stop sign generally have the highest AP50 on the subset, but the small sample means a few examples can substantially affect scores. The validation example shown in the presentation detects a dog with approximately 0.3 confidence, below the integrated pairing threshold 0.35, and misses two bicycles and a truck in the background. This illustrates small/occluded-object errors, not a new quantitative metric. Trucks are not an integrated navigation class even though the full validation includes them.

**Recovered visual evidence from slide 13 of the final presentation (`nav_wearable.pptx`):**

![Ground-truth bounding boxes on the validation photograph](assets/validation_ground_truth.png)

*Ground truth: motorcycle, two bicycles, truck and dog. This is the labeled example used in the team's final presentation.*

![INT8 640 predictions on the same photograph](assets/validation_int8_640_prediction.png)

*Prediction: motorcycle at approximately 0.6 confidence and dog at approximately 0.3. The bicycles and truck are missed. The motorcycle is not among the nine runtime navigation classes. The dog is below the 0.35 pairing threshold. These are validation illustrations, not screenshots of the integrated live runtime.*

The repository stores six diagnostic figures per model (24 total): raw confusion matrix, normalized confusion matrix, F1 curve, PR curve, precision curve, recall curve. It also stores 18 validation example JPGs: three prediction batches per variant (12) and three label batches per input size (6). Direct links:

| Variant | Confusion matrix | PR curve | F1 curve | Example |
|---|---|---|---|---|
| FP32 640 | [matrix](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_640/confusion_matrix.png) | [PR](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_640/pr_curve.png) | [F1](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_640/f1_curve.png) | [batch 0](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/fp32_640_batch0.jpg) |
| INT8 640 | [matrix](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_640/confusion_matrix.png) | [PR](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_640/pr_curve.png) | [F1](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_640/f1_curve.png) | [batch 0](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/int8_640_batch0.jpg) |
| FP32 320 | [matrix](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_320/confusion_matrix.png) | [PR](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_320/pr_curve.png) | [F1](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_320/f1_curve.png) | [batch 0](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/fp32_320_batch0.jpg) |
| INT8 320 | [matrix](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_320/confusion_matrix.png) | [PR](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_320/pr_curve.png) | [F1](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_320/f1_curve.png) | [batch 0](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/int8_320_batch0.jpg) |

Ground-truth comparison: [640 label batch 0](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/labels_640_batch0.jpg), [320 label batch 0](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/labels_320_batch0.jpg). The remaining plots and batches are in [results/figures](https://github.com/PreLabHomework/nav-wearable/tree/main/results/figures). Matrix plot thresholds and validation-selected best-F1 thresholds are not necessarily identical; do not expect every matrix cell to reproduce the CSV recall.

## 10. Hardware verification and full-system test

### 10.1 Component tests

| Component | Reported result | Observation |
|---|---|---|
| Camera | Pass | Captured and saved a frame; module recognized as imx708 |
| Ultrasonic sensor | Pass | Live distances responded to objects/hand movement |
| Vibration | Pass | Slow, fast, solid, off patterns demonstrated |
| Live detection | Pass | Person repeatedly identified; first example confidence 0.88 |
| Audio | Integrated clip playback reported | Exact listening test measurements and individual audio test result not recovered |
| Logic tests | 19 passing reported | Zone, hysteresis, pairing and audio rules |

These are functional checks, not measured calibration accuracy, sensitivity or reliability. The user did not perform new tests during this documentation session.

### 10.2 First whole-system run

A 30-second uncontrolled test used INT8 640 with camera, ultrasonic sensor, wristband and logging running together, nominally 20 Hz. The team reported 582 ticks (about 19.4 ticks/s, approximately 97% of 600 nominal ticks over 30 s). This is not 582 independent camera frames: the latest detection can be reused over multiple loop ticks.

| Zone | Ticks | Share | Mean recorded distance |
|---|---:|---:|---:|
| STOP | 409 | 70.27% | 46 cm |
| FAST | 36 | 6.19% | 155 cm |
| SLOW | 130 | 22.34% | 187 cm |
| SILENT | 7 | 1.20% | 397 cm |
| **Total** | **582** | **100%** | — |

| Pairing outcome | Ticks | Share of all ticks |
|---|---:|---:|
| Paired person | 194 | 33.33% |
| Paired dog | 4 | 0.69% |
| All paired | 198 | 34.02% |
| Unpaired | 384 | 65.98% |

FAST averaged 155 cm because the hysteresis retains a more urgent state temporarily beyond the nominal 150 cm edge. STOP dominates because the target was near for much of this particular run. Unpaired results may reflect no qualifying fresh/confident detection, objects outside the sensor cone, occlusion or mismatched sensing. A 34.02% paired fraction is **not** camera accuracy, object recall or verified sensor-fusion correctness because this run lacks ground truth. The physical stop delay, precise audio playback success, false alarms per minute and walking performance were not quantified. Raw `events.csv` for the historical run was not recovered here; these counts come from the published result summary.

## 11. Reproduction and operating instructions

### 11.1 Clone both repositories

```bash
git clone https://github.com/yashasbm24/ece554-vision.git
git clone https://github.com/PreLabHomework/nav-wearable.git
```

For each checkout, preserve `git rev-parse HEAD`, `git status --short`, Python version, installed package versions, source checkpoint hash, exported model hashes and dataset manifests when recording a new result. Do not commit raw images without checking rights, credentials, private machine paths or unnecessary environment files.

### 11.2 Personal Windows setup

```powershell
cd ece554-vision
python -m venv ece554
.\ece554\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import ultralytics, torch; print(ultralytics.__version__, torch.__version__)"
```

Install the appropriate PyTorch CPU/GPU wheel for the platform if needed. The checked-in requirements file is not a complete transitive dependency lock. Download original COCO images and labels, restore subset and manifests if available, edit dataset YAML paths, and place pretrained weights under `models/yolov8n.pt`. If using automatic stock weight download, `--model yolov8n.pt` resolves through Ultralytics. Run baseline and subset separately:

```powershell
python src/evaluate_model.py --model models/yolov8n.pt --data datasets/coco/data.yaml --device cpu --name coco_full_baseline
python src/evaluate_model.py --model models/yolov8n.pt --data datasets/coco2017-val-subset/data.yaml --device cpu --name coco_subset_baseline
```

To verify fine-tuned weights before attempting validation:

```powershell
Get-ChildItem outputs -Recurse -Filter best.pt
```

Use the actual returned path; if none exists, fine-tuning must finish or the checkpoint must be restored. If running training again, first restore `downloads/coco2017labels.zip` and the referenced `train2017` images/labels. Commands in Section 5 describe the original configuration, not a claim of successful rerun.

### 11.3 Raspberry Pi environment and access

Original team access used Raspberry Pi Connect (`https://connect.raspberrypi.com`), device Thinker, **Connect via → Remote shell**, with the authorized team account. Screen sharing is used for GUI Bluetooth setup. The team reported no sudo password; avoid `sudo` on that environment. The committed `pi_setup.sh` assumes an older OS/Python and admin access, so the actual setup was manual with a user-level venv. Confirm the system already provides Picamera2, gpiozero and OpenCV before proceeding.

```bash
cd ~/nav-wearable
python3 -m venv --system-site-packages ~/navenv   # only if environment not already created
source ~/navenv/bin/activate
mkdir -p "$HOME/tmp"
TMPDIR="$HOME/tmp" python -m pip install 'ultralytics==8.4.212' ai-edge-litert
python -c 'import ultralytics, ai_edge_litert; print(ultralytics.__version__)'
```

The original system was Debian 13/Python 3.13, not Bookworm/Python 3.11. The `/tmp` RAM disk was about 1.9 GB and filled during installation; redirecting temp files into the home directory addressed that issue. Paste long commands separately in the browser shell. After reconnecting, repeat `cd ~/nav-wearable` and `source ~/navenv/bin/activate`.

### 11.4 File transfer and output recovery

The original chats show Windows CMD was used for transferring data, followed by the `evaluation_results.tar.gz` upload. Exact original IP, SCP invocation and archive command were not recovered. The following are **reproduction templates**, not verbatim history. When authorized SSH is available and the Pi is reachable from the Windows machine:

```cmd
scp wearable_export_kit.zip dleon@PI_HOST:~/
scp dleon@PI_HOST:~/nav-wearable/evaluation_results.tar.gz .
```

Replace `PI_HOST` with the actual authorized hostname/IP; Raspberry Pi Connect browser access alone does not establish SSH reachability. Use the original team repo for committed scripts/models instead of copying unnecessarily. On the Pi, an example archive command after evaluating all four variants is:

```bash
tar -czf evaluation_results.tar.gz outputs/fp32_640 outputs/int8_640 outputs/fp32_320 outputs/int8_320
```

Historically, `yashas/evaluate_model.py` was used in the Pi working tree, with `coco2017-val-subset/data.yaml` and `outputs/{fp32_640,int8_640,fp32_320,int8_320}`. The published team repo places the equivalent evaluator at `ml_pipeline/evaluate_model.py`; use the public layout when reproducing today. Inspect the archive listing (`tar -tzf evaluation_results.tar.gz`) before extracting trusted local results. The original archive is not bundled with this README.

### 11.5 Hardware checks and simulation

```bash
rpicam-hello --list-cameras
python smoke_test.py camera
python smoke_test.py sensor
python smoke_test.py motor
python smoke_test.py yolo
python smoke_test.py audio
aplay -l
python -m unittest discover -s tests
python main.py --sim --seconds 6
```

Use a stationary, controlled test environment. Check camera/wiring first; do not use the prototype for real road-crossing decisions. Simulation is a logic test, not a performance benchmark.

### 11.6 Run the four-model accuracy evaluation

From the team repository root; set the data path to the restored subset YAML (absolute path recommended):

```bash
DATA="$HOME/nav-wearable/coco2017-val-subset/data.yaml"  # change to actual restored path
python ml_pipeline/evaluate_model.py --model models/wearable_fp32_640.tflite --data "$DATA" --imgsz 640 --device cpu --name fp32_640
python ml_pipeline/evaluate_model.py --model models/wearable_int8_640.tflite --data "$DATA" --imgsz 640 --device cpu --name int8_640
python ml_pipeline/evaluate_model.py --model models/wearable_fp32_320.tflite --data "$DATA" --imgsz 320 --device cpu --name fp32_320
python ml_pipeline/evaluate_model.py --model models/wearable_int8_320.tflite --data "$DATA" --imgsz 320 --device cpu --name int8_320
```

Collect `metrics.json`, `per_class_metrics.csv`, confusion matrices, plots and examples for all four. Same checkpoint family, input dimensions as stated, dataset and evaluation settings must be preserved. If the original exact subset cannot be restored, label the new results as a new subset; do not claim an exact replication.

### 11.7 Run matched replay latency tests

The following commands explicitly request 40 frames including five warm-up frames to obtain 35 measured frames, matching the documented sample count; the exact historical invocation was not recovered. Run from the team root, with no rendering or speaking enabled for timing. Use a new output folder for each run.

```bash
python ml_pipeline/wearable.py --model models/wearable_fp32_640.tflite --source ml_pipeline/replay.mp4 --output outputs/replay_fp32_640 --imgsz 640 --frames 40 --warmup 5
python ml_pipeline/wearable.py --model models/wearable_int8_640.tflite --source ml_pipeline/replay.mp4 --output outputs/replay_int8_640 --imgsz 640 --frames 40 --warmup 5
python ml_pipeline/wearable.py --model models/wearable_fp32_320.tflite --source ml_pipeline/replay.mp4 --output outputs/replay_fp32_320 --imgsz 320 --frames 40 --warmup 5
python ml_pipeline/wearable.py --model models/wearable_int8_320.tflite --source ml_pipeline/replay.mp4 --output outputs/replay_int8_320 --imgsz 320 --frames 40 --warmup 5
vcgencmd get_throttled
vcgencmd measure_temp
```

Record `benchmark.json` and `detections.jsonl`. The separate `benchmark_latency.py` supports image-folder input, default 200 measurements after 10 warmups, cycles frames and produces mean/p50/p95/p99/min/max for preprocess/inference/postprocess and prediction wall time, plus mean FPS and thermal readings in `bench_<tag>.json`. Do not mistake random synthetic noise frames for a representative scene benchmark or mix its timing with the published replay medians.

### 11.8 Integrated demonstration

Historical final demo command:

```bash
python main.py --model models/wearable_int8_640.tflite --model-tag int8_640 --seconds 120
```

Other variants:

```bash
python main.py --model models/wearable_fp32_640.tflite --model-tag fp32_640 --imgsz 640 --seconds 120
python main.py --model models/wearable_fp32_320.tflite --model-tag fp32_320 --imgsz 320 --seconds 120
python main.py --model models/wearable_int8_320.tflite --model-tag int8_320 --imgsz 320 --seconds 120
```

In the classroom test, hold the module and move camera/sensor toward a controlled target. Expected haptics progress from off to slow to fast to solid as measured distance decreases. This is a bench/demo procedure, not independent navigation. Ctrl+C stops the run and closes the log. Use `--speaker espeak` only if available; default `--audio-dir ml_pipeline/alerts` uses prerecorded class clips. `--seconds 0` runs hardware until interrupted.

To summarize the latest run (using CSV-aware parsing is preferable because audio text contains commas):

```bash
python - <<'PY'
from pathlib import Path
from collections import Counter, defaultdict
import csv, statistics
p = sorted(Path('logs').glob('*/events.csv'))[-1]
rows = list(csv.DictReader(p.open()))
print('log:', p, 'ticks:', len(rows))
print('zones:', Counter(r['zone_name'] for r in rows))
print('pairing:', Counter((r['paired'],r['det_cls']) for r in rows))
d = defaultdict(list)
for r in rows:
    if r['distance_cm']:
        d[r['zone_name']].append(float(r['distance_cm']))
print('mean cm:', {k: statistics.mean(v) for k,v in d.items()})
PY
```

### 11.9 Bench scripts still to execute and future test design

```bash
python bench_sensor.py accuracy 30 60 100 150 200 300
python bench_sensor.py cone --distance 150 --steps 0 10 20 30 40 50 60
```

Both default to 50 sampled reads per placement, ~0.06 s between reads. Accuracy CSV fields: true_cm, mean_cm, err_cm, std_cm, no_echo_pct. Cone CSV fields: offset_cm, angle_deg (`atan2(offset,distance)`), detect_rate. Use a flat target, tape measure, and controlled lateral offsets. The original planned acceptance rule for cone estimation was ≥80% detection at 150 cm; this is a bench tuning rule, not a general safety reliability target. Validate both left and right angles and target types; write the measured cone into `config.py` only after testing. No actual bench result CSVs were present in the recovered records.

The remaining team plan: power bank + USB meter for at least 10 minutes, record draw/temperature/throttle and runtime, compare approach speeds with person/chair/wall at multiple distances and outdoor lighting conditions. Supervised controlled trials with appropriate safety safeguards must precede any human navigation study. Record independently labeled ground truth and instrument physical alert latency rather than estimating it from inference FPS.

## 12. File inventory

### 12.1 Personal repository: tracked files

```text
ece554-vision/
├── .gitignore
├── README.md
├── requirements.txt
├── datasets/
│   ├── coco/data.yaml
│   └── coco2017-val-subset/{README.md,data.yaml}
└── src/
    ├── evaluate_model.py
    ├── export_wearable.py
    ├── finetune_street.py
    ├── live_detect.py
    ├── make_alert_audio.ps1
    ├── pack_export.py
    └── wearable.py
```

| File | Responsibility |
|---|---|
| `.gitignore` | Excludes local generated data, weights, outputs and environment artifacts; dataset YAML/docs remain tracked |
| `requirements.txt` | Pins Ultralytics and PyYAML |
| `datasets/coco/data.yaml` | Full COCO classes and train/val dataset location |
| `datasets/coco2017-val-subset/data.yaml` | Targeted subset configuration using same class map |
| `datasets/coco2017-val-subset/README.md` | Documents sample selection and source links |
| `src/evaluate_model.py` | Validation, plots, aggregate JSON and per-class CSV |
| `src/finetune_street.py` | Create target-enriched manifests and exploratory CPU fine-tune |
| `src/live_detect.py` | Basic webcam/video GUI preview |
| `src/wearable.py` | Nine-class detector JSONL interface, optional video/audio and replay timing |
| `src/make_alert_audio.ps1` | Windows audio clip generation helper; script body not independently inspected here |
| `src/pack_export.py` | Package checkpoint, calibration data, replay, scripts and WAVs |
| `src/export_wearable.py` | Same-checkpoint FP32/INT8 LiteRT export and smoke test |

### 12.2 Team repository: tracked file families

```text
nav-wearable/
├── README.md
├── main.py
├── config.py
├── contracts.py
├── detector.py
├── sensor.py
├── pairing.py
├── alert_zones.py
├── haptic.py
├── audio.py
├── logger.py
├── sim.py
├── smoke_test.py
├── bench_sensor.py
├── benchmark_latency.py
├── quantize_int8.py
├── pi_setup.sh
├── docs/RUNBOOK.md
├── tests/test_logic.py
├── ml_pipeline/
│   ├── README.txt
│   ├── evaluate_model.py
│   ├── export_wearable.py
│   ├── wearable.py
│   ├── replay.mp4
│   └── alerts/
│       ├── backpack.wav
│       ├── bench.wav
│       ├── bicycle.wav
│       ├── car.wav
│       ├── chair.wav
│       ├── dog.wav
│       ├── person.wav
│       ├── stop_sign.wav
│       └── traffic_light.wav
├── models/
│   ├── wearable_fp32_640.tflite
│   ├── wearable_int8_640.tflite
│   ├── wearable_fp32_320.tflite
│   └── wearable_int8_320.tflite
└── results/
    ├── RESULTS.md
    ├── summary_metrics.csv
    ├── per_class_metrics_all_54.csv
    ├── per_class_nine_classes.csv
    └── figures/
        ├── fp32_640/     # six diagnostic PNG files
        ├── int8_640/     # six diagnostic PNG files
        ├── fp32_320/     # six diagnostic PNG files
        ├── int8_320/     # six diagnostic PNG files
        └── val_examples/ # 18 JPG images
```

| File | Responsibility |
|---|---|
| `main.py` | Hardware/simulation construction, loop, CLI, cleanup |
| `config.py` | Central class list, pins, thresholds, geometry, timings |
| `contracts.py` | Shared dataclasses, zone enum |
| `detector.py` | Camera adapter, Ultralytics backend, detector thread |
| `sensor.py` | gpiozero ultrasonic adapter, range validity |
| `pairing.py` | Center cone geometry, object filtering and matching |
| `alert_zones.py` | Raw zone mapping and stateful hysteresis/echo hold |
| `haptic.py` | Vibration output control |
| `audio.py` | Announcer policy, clip mapping, aplay/espeak adapters |
| `logger.py` | CSV, metadata and cached Pi health monitoring |
| `sim.py` | Fake hardware adapters to test without GPIO |
| `smoke_test.py` | Individual hardware component checks |
| `bench_sensor.py` | Accuracy and cone measurements |
| `benchmark_latency.py` | Additional timing methodology with percentiles |
| `quantize_int8.py` | Earlier standalone quantization helper |
| `pi_setup.sh` | Admin-capable standard Pi setup script; historical actual setup differs |
| `tests/test_logic.py` | Firmware logic unit tests |
| `docs/RUNBOOK.md` | Hardware setup, access, run commands and troubleshooting |
| `ml_pipeline/` | Transferred detector/evaluation/export code, replay and clips |
| `models/` | Four final binary LiteRT artifacts |
| `results/` | Published accuracy, replay timing, full-system summary, raw per-class CSVs and visual diagnostics |

The linked Git trees are the source of this inventory. Several file bodies were not separately inspected (`haptic.py`, `sim.py`, `smoke_test.py`, `tests/test_logic.py`, `make_alert_audio.ps1`), so their responsibilities follow the repository documentation rather than an exhaustive function-by-function audit. Raw media and checkpoints from the personal local experiments, calibration set and original `logs/` are not part of this inventory.

## 13. Failures, limitations and next steps

| Issue / attempted change | Result / disposition |
|---|---|
| Stock YOLO detects generic traffic light only | Motivated local state and countdown experiments; final deployed class remains generic |
| Direction relevance of lights | Investigated but no validated assignment to the user's crossing; centered obstacle pairing is not traffic-light association |
| Missing small/distant objects | Confirmed by low recall, low backpack/chair AP and examples; more data and higher resolution needed |
| Fine-tuning | Historical recall increase but mAP50–95/F1 fell; later checkpoint load failed; no verified improved model deployed |
| Missing `best.pt` | Original checkpoint unavailable; find actual completed run directory before evaluating |
| Windows LiteRT export unsupported in original setup | Exported on Linux x86-64 with pinned tooling, transferred final models |
| Pi OS/Python mismatch with planned setup | Debian 13/Python 3.13 handled through user-level venv and compatible LiteRT wheels |
| No sudo password | Avoided admin installations, used system packages visible via venv and prerecorded clips |
| `/tmp` full | Used `TMPDIR=$HOME/tmp` for large installs |
| Camera empty frames | Added two-second warm-up; reseat ribbon only with power off if needed |
| Motor pin order/voltage | Verified module IN/VCC/GND; used 5 V module supply with compatible control input |
| Audio device selection | `aplay -l`; wired output or paired Bluetooth via desktop; fallback clips |
| Thread `_stop` name collision | Renamed stop event `_halt` |
| Low FP32 640 throughput | Quantization and resolution reduction produced 4.7 / 16.5 FPS alternatives |
| 320 px reduced recall | Demo selected INT8 640; 320 option remains for speed experiments |
| Narrow ultrasonic beam | Cone pairing, but no calibrated angle or multi-obstacle range mapping |
| Lost echo/stale detections | Hold and freshness rules; persistent sensor failure still can lead to silent state, needs fault-specific alerts |
| Packaging | Mount aligned sensor/camera, strap wristband, secure wiring and power; final enclosure not verified |
| Sensor calibration, heat, power and walking trials | Scripts/plans exist, measured calibration/runtime/safety results not yet recovered or reported |

Future engineering priorities, in suggested order (not completed work):

1. Recover original checkpoint, data manifests, all raw logs and local experimental code; create versioned, reproducible runs and hashes.
2. Calibrate range and cone for target material, angle, temperature and lighting conditions. Add explicit sensor/worker fault state rather than equating invalid measurements with silence. Measure physical alert delay and test failure modes.
3. Improve recall for critical navigation classes with independent labeled street/indoor datasets, especially backpack, chair, bicycle, traffic light and car. Include obstacles not in COCO's nine-class subset (curbs, steps, barriers), while guarding against false reassurance.
4. Compare training with a stronger backbone, improved targeted data and appropriate augmentation; evaluate both full COCO and independent navigation-specific test splits. Compare frozen layers, longer schedules and multiple seeds, and measure per-class outcomes. Do not claim improvement without a saved checkpoint and held-out test.
5. Explore high-resolution signal crops, temporal tracking and robust pedestrian symbol/digit evaluation. Distinguish unknown signals, don't infer safe crossing. Associate each signal with a specific crossing before reporting state.
6. Improve model/sensor fusion beyond largest-box matching (calibrated mounting, multi-range sensors or depth, timestamps, tracking). Validate pairing accuracy separately from detection accuracy.
7. Repeat speed benchmarks with warm-up, p50/p95/p99, thermal and power monitoring; measure full-system latency and runtime under sustained load. Investigate faster edge hardware/accelerators if accuracy at usable frame rates is insufficient.
8. Develop supervised test protocols and accessibility-focused user feedback only after basic failure and safety criteria are established. Prototype must remain supplementary and not substitute for established mobility aids.

## 14. Evidence and reproducibility checklist

| Evidence | Status |
|---|---|
| Exact personal GitHub repository | Located and inspected |
| Exact teammate/team GitHub repository | Located and inspected |
| Final four `.tflite` names and sizes | Confirmed from team Git tree |
| Full Pi summary metrics, all 54 class CSV, nine-class CSV, plots | Published in team repository; direct links included; aggregate and all 36 navigation rows transcribed above |
| Personal full COCO baseline | Recovered terminal output and precise summary |
| Full personal per-class raw baseline CSV | Not recovered; selected terminal rows included |
| Exact 105-image subset manifest and 225-image calibration manifest | Not in current repository snapshot; dataset selection and counts documented |
| Original `evaluation_results.tar.gz` | Referenced in historical chat; bytes unavailable, team published results used instead |
| Personal `wearable_comparison.csv`, `benchmark.json`, export ZIPs | Historical paths recovered; raw local artifacts unavailable |
| Local pedestrian-state/countdown/direction source revision | Not present in published snapshot; historical observations documented with limitations |
| Fine-tune checkpoint and exact run logs | Unavailable; partial historical comparison and later failure documented |
| Original 582-row hardware CSV | Summary verified against published results; raw log not recovered |
| Component test evidence | Team presentation/report; raw timestamps and exact test measurements unavailable |
| Physical alert latency, calibrated zones, power, battery, outdoor/walking trials | Not established |
| Original chat images | 35 image entries located in the ECE 554 Library folder; raw-byte access unavailable for all 35 |
| Slide 13 validation images | Two original PNGs extracted from final presentation and bundled locally |
| Published evaluation figure gallery | All 42 published figures referenced inline in Section 15; external links require internet access |

### Source hierarchy and citation notes

For final Pi metrics, use the published [results CSV](https://github.com/PreLabHomework/nav-wearable/blob/main/results/summary_metrics.csv) over rounded slide values or résumé summaries. For all class-level values, use the [full class CSV](https://github.com/PreLabHomework/nav-wearable/blob/main/results/per_class_metrics_all_54.csv). For firmware behavior, use actual [source code](https://github.com/PreLabHomework/nav-wearable), including differences from informal slide descriptions. For the personal full validation, use the original saved terminal transcript `Pasted text(1).txt` and local run directory `outputs/coco_full_baseline` if restored. The Dec 3 presentation `nav_wearable.pptx` records the final demo and team observations. Historical chat reports without raw artifacts are marked as such. Calculated percentages, ratios, geometric band and comparative deltas in this README are derived from source values, not new measured outcomes.

### Dependencies and licensing

- Ultralytics YOLOv8: https://github.com/ultralytics/ultralytics (team README identifies AGPL-3.0; consult applicable distribution terms and any commercial licensing requirements).
- COCO 2017 data: https://cocodataset.org/#termsofuse (dataset annotations and individual image licenses may differ).
- Picamera2: https://github.com/raspberrypi/picamera2.
- GPIO Zero: https://github.com/gpiozero/gpiozero.
- LiteRT, PyTorch, OpenCV, Python, PyYAML and system audio tools retain their own licenses.
- Team audio clips were recorded by the team. No license was established for all project-owned code by this review; do not infer an open-source license merely from public Git visibility.

### Final conclusion

The project demonstrated a working edge-computer-vision and ultrasonic prototype, not a clinically or safety-validated navigation device. The strongest supported finding is that post-training INT8 quantization at 640 retains nearly the same navigation-class mean AP50 and recall as FP32 640 while substantially reducing inference time and model size. The fastest configuration, INT8 320, reaches roughly 16.5 detector FPS on the Pi but loses considerable recall. The team chose INT8 640 as its demo compromise. Earlier fine-tuning and pedestrian-signal recognition experiments exposed important weaknesses and requirements for subsequent development, but were not verified as part of the final deployed model. This record preserves both successes and failures and explicitly distinguishes measured results from design placeholders and future work.


## 15. Visual evidence gallery and screenshot inventory

### 15.1 Recovered local images

The two PNGs included in `assets/` are the original embedded images extracted from the team presentation, not newly generated or recreated screenshots. See Section 9.7 for the displayed images and interpretation. They remain viewable offline when the ZIP is extracted and this Markdown file is opened with an image-capable Markdown viewer.

### 15.2 Published diagnostic figures (24 external images)

The following images correspond to files in the inspected team Git tree. They are embedded using the actual repository paths, but their binary contents could not be downloaded into this package. Viewing depends on access to GitHub and whether the Markdown viewer permits remote images. Use the source link beneath each image if it does not render. These are repository evaluation outputs, not recovered uploads from chat.

#### FP32 640

**Confusion matrix: fp32_640**

![Confusion matrix for fp32_640](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/fp32_640/confusion_matrix.png)

Raw matching and classification counts, including background errors. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_640/confusion_matrix.png).

**Normalized confusion matrix: fp32_640**

![Normalized confusion matrix for fp32_640](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/fp32_640/confusion_matrix_normalized.png)

Normalized class confusion; inspect systematic errors. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_640/confusion_matrix_normalized.png).

**Precision-recall curve: fp32_640**

![Precision-recall curve for fp32_640](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/fp32_640/pr_curve.png)

Shows the precision–recall trade-off used to interpret AP. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_640/pr_curve.png).

**F1-confidence curve: fp32_640**

![F1-confidence curve for fp32_640](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/fp32_640/f1_curve.png)

Shows F1 across confidence thresholds. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_640/f1_curve.png).

**Precision-confidence curve: fp32_640**

![Precision-confidence curve for fp32_640](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/fp32_640/precision_curve.png)

Shows how precision changes with the confidence threshold. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_640/precision_curve.png).

**Recall-confidence curve: fp32_640**

![Recall-confidence curve for fp32_640](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/fp32_640/recall_curve.png)

Shows how recall changes with the confidence threshold. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_640/recall_curve.png).

#### INT8 640

**Confusion matrix: int8_640**

![Confusion matrix for int8_640](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/int8_640/confusion_matrix.png)

Raw matching and classification counts, including background errors. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_640/confusion_matrix.png).

**Normalized confusion matrix: int8_640**

![Normalized confusion matrix for int8_640](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/int8_640/confusion_matrix_normalized.png)

Normalized class confusion; inspect systematic errors. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_640/confusion_matrix_normalized.png).

**Precision-recall curve: int8_640**

![Precision-recall curve for int8_640](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/int8_640/pr_curve.png)

Shows the precision–recall trade-off used to interpret AP. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_640/pr_curve.png).

**F1-confidence curve: int8_640**

![F1-confidence curve for int8_640](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/int8_640/f1_curve.png)

Shows F1 across confidence thresholds. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_640/f1_curve.png).

**Precision-confidence curve: int8_640**

![Precision-confidence curve for int8_640](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/int8_640/precision_curve.png)

Shows how precision changes with the confidence threshold. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_640/precision_curve.png).

**Recall-confidence curve: int8_640**

![Recall-confidence curve for int8_640](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/int8_640/recall_curve.png)

Shows how recall changes with the confidence threshold. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_640/recall_curve.png).

#### FP32 320

**Confusion matrix: fp32_320**

![Confusion matrix for fp32_320](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/fp32_320/confusion_matrix.png)

Raw matching and classification counts, including background errors. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_320/confusion_matrix.png).

**Normalized confusion matrix: fp32_320**

![Normalized confusion matrix for fp32_320](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/fp32_320/confusion_matrix_normalized.png)

Normalized class confusion; inspect systematic errors. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_320/confusion_matrix_normalized.png).

**Precision-recall curve: fp32_320**

![Precision-recall curve for fp32_320](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/fp32_320/pr_curve.png)

Shows the precision–recall trade-off used to interpret AP. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_320/pr_curve.png).

**F1-confidence curve: fp32_320**

![F1-confidence curve for fp32_320](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/fp32_320/f1_curve.png)

Shows F1 across confidence thresholds. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_320/f1_curve.png).

**Precision-confidence curve: fp32_320**

![Precision-confidence curve for fp32_320](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/fp32_320/precision_curve.png)

Shows how precision changes with the confidence threshold. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_320/precision_curve.png).

**Recall-confidence curve: fp32_320**

![Recall-confidence curve for fp32_320](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/fp32_320/recall_curve.png)

Shows how recall changes with the confidence threshold. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/fp32_320/recall_curve.png).

#### INT8 320

**Confusion matrix: int8_320**

![Confusion matrix for int8_320](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/int8_320/confusion_matrix.png)

Raw matching and classification counts, including background errors. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_320/confusion_matrix.png).

**Normalized confusion matrix: int8_320**

![Normalized confusion matrix for int8_320](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/int8_320/confusion_matrix_normalized.png)

Normalized class confusion; inspect systematic errors. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_320/confusion_matrix_normalized.png).

**Precision-recall curve: int8_320**

![Precision-recall curve for int8_320](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/int8_320/pr_curve.png)

Shows the precision–recall trade-off used to interpret AP. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_320/pr_curve.png).

**F1-confidence curve: int8_320**

![F1-confidence curve for int8_320](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/int8_320/f1_curve.png)

Shows F1 across confidence thresholds. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_320/f1_curve.png).

**Precision-confidence curve: int8_320**

![Precision-confidence curve for int8_320](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/int8_320/precision_curve.png)

Shows how precision changes with the confidence threshold. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_320/precision_curve.png).

**Recall-confidence curve: int8_320**

![Recall-confidence curve for int8_320](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/int8_320/recall_curve.png)

Shows how recall changes with the confidence threshold. [Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/int8_320/recall_curve.png).

### 15.3 Validation label and prediction examples (18 external images)

Compare the labeled examples and predictions for the same input size and batch number. The files are external GitHub images, not offline assets.

#### 640 px, validation batch 0

**Ground truth**

![Ground truth, 640 px, batch 0](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/labels_640_batch0.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/labels_640_batch0.jpg).

**FP32 predictions**

![FP32 predictions, 640 px, batch 0](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/fp32_640_batch0.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/fp32_640_batch0.jpg).

**INT8 predictions**

![INT8 predictions, 640 px, batch 0](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/int8_640_batch0.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/int8_640_batch0.jpg).

#### 640 px, validation batch 1

**Ground truth**

![Ground truth, 640 px, batch 1](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/labels_640_batch1.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/labels_640_batch1.jpg).

**FP32 predictions**

![FP32 predictions, 640 px, batch 1](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/fp32_640_batch1.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/fp32_640_batch1.jpg).

**INT8 predictions**

![INT8 predictions, 640 px, batch 1](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/int8_640_batch1.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/int8_640_batch1.jpg).

#### 640 px, validation batch 2

**Ground truth**

![Ground truth, 640 px, batch 2](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/labels_640_batch2.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/labels_640_batch2.jpg).

**FP32 predictions**

![FP32 predictions, 640 px, batch 2](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/fp32_640_batch2.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/fp32_640_batch2.jpg).

**INT8 predictions**

![INT8 predictions, 640 px, batch 2](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/int8_640_batch2.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/int8_640_batch2.jpg).

#### 320 px, validation batch 0

**Ground truth**

![Ground truth, 320 px, batch 0](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/labels_320_batch0.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/labels_320_batch0.jpg).

**FP32 predictions**

![FP32 predictions, 320 px, batch 0](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/fp32_320_batch0.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/fp32_320_batch0.jpg).

**INT8 predictions**

![INT8 predictions, 320 px, batch 0](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/int8_320_batch0.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/int8_320_batch0.jpg).

#### 320 px, validation batch 1

**Ground truth**

![Ground truth, 320 px, batch 1](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/labels_320_batch1.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/labels_320_batch1.jpg).

**FP32 predictions**

![FP32 predictions, 320 px, batch 1](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/fp32_320_batch1.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/fp32_320_batch1.jpg).

**INT8 predictions**

![INT8 predictions, 320 px, batch 1](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/int8_320_batch1.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/int8_320_batch1.jpg).

#### 320 px, validation batch 2

**Ground truth**

![Ground truth, 320 px, batch 2](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/labels_320_batch2.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/labels_320_batch2.jpg).

**FP32 predictions**

![FP32 predictions, 320 px, batch 2](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/fp32_320_batch2.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/fp32_320_batch2.jpg).

**INT8 predictions**

![INT8 predictions, 320 px, batch 2](https://raw.githubusercontent.com/PreLabHomework/nav-wearable/main/results/figures/val_examples/int8_320_batch2.jpg)

[Open source image](https://github.com/PreLabHomework/nav-wearable/blob/main/results/figures/val_examples/int8_320_batch2.jpg).

### 15.4 Historical user-uploaded image inventory (35 records, images unavailable)

All 35 non-generated image entries found in the `/ECE 554` Library folder were selected for retrieval. Every original-byte retrieval failed. This inventory records the metadata, not the image contents; the exact subject of each image has not been inferred from the filename. Other prior chat images not indexed in this folder may exist. Once the original files are available, they can be added to `assets/screenshots/` and associated with their respective experiments.

| # | Created (UTC) | Original filename | Recovery status |
|---:|---|---|---|
| 1 | 2026-11-15 16:03:30 | `image.png` | Original bytes unavailable |
| 2 | 2026-11-19 22:05:48 | `image(1).png` | Original bytes unavailable |
| 3 | 2026-11-19 22:06:19 | `image(2).png` | Original bytes unavailable |
| 4 | 2026-11-19 22:56:14 | `image(3).png` | Original bytes unavailable |
| 5 | 2026-11-20 01:06:10 | `image(4).png` | Original bytes unavailable |
| 6 | 2026-11-20 01:13:11 | `image(5).png` | Original bytes unavailable |
| 7 | 2026-11-29 21:29:38 | `image(6).png` | Original bytes unavailable |
| 8 | 2026-11-29 21:38:28 | `image(7).png` | Original bytes unavailable |
| 9 | 2026-12-01 19:00:52 | `IMG_C98B2769-0464-4BAD-B122-4EC308A86B52.jpeg` | Original bytes unavailable |
| 10 | 2026-12-01 19:21:40 | `IMG_4B167BD1-2F43-4063-AAC4-C655EA5AE0B1.jpeg` | Original bytes unavailable |
| 11 | 2026-12-01 19:26:17 | `IMG_388EC287-A3C4-4A17-BE48-3F5A0F81C278.jpeg` | Original bytes unavailable |
| 12 | 2026-12-01 20:00:27 | `image(8).png` | Original bytes unavailable |
| 13 | 2026-12-01 20:09:29 | `image(9).png` | Original bytes unavailable |
| 14 | 2026-12-01 20:19:27 | `image(10).png` | Original bytes unavailable |
| 15 | 2026-12-01 20:22:43 | `image(20261201-202244).png` | Original bytes unavailable |
| 16 | 2026-12-01 20:26:21 | `image(20261201-202622).png` | Original bytes unavailable |
| 17 | 2026-12-01 20:31:40 | `image(20261201-203141).png` | Original bytes unavailable |
| 18 | 2026-12-01 20:37:39 | `image(20261201-203740).png` | Original bytes unavailable |
| 19 | 2026-12-03 02:43:09 | `image.webp` | Original bytes unavailable |
| 20 | 2026-12-03 02:43:19 | `image(1).webp` | Original bytes unavailable |
| 21 | 2026-12-03 02:43:36 | `image(2).webp` | Original bytes unavailable |
| 22 | 2026-12-03 02:43:49 | `image(3).webp` | Original bytes unavailable |
| 23 | 2026-12-03 02:46:47 | `image(4).webp` | Original bytes unavailable |
| 24 | 2026-12-03 02:47:15 | `image(5).webp` | Original bytes unavailable |
| 25 | 2026-12-03 02:48:29 | `image(6).webp` | Original bytes unavailable |
| 26 | 2026-12-03 02:51:38 | `image(7).webp` | Original bytes unavailable |
| 27 | 2026-12-03 02:51:59 | `image(8).webp` | Original bytes unavailable |
| 28 | 2026-12-03 02:52:33 | `image(9).webp` | Original bytes unavailable |
| 29 | 2026-12-03 02:53:02 | `image(10).webp` | Original bytes unavailable |
| 30 | 2026-12-03 03:03:16 | `image(20261203-030317).webp` | Original bytes unavailable |
| 31 | 2026-12-03 03:03:31 | `image(20261203-030331).webp` | Original bytes unavailable |
| 32 | 2026-12-03 03:11:57 | `image(20261203-031158).webp` | Original bytes unavailable |
| 33 | 2026-12-03 03:12:04 | `image(20261203-031204).webp` | Original bytes unavailable |
| 34 | 2026-12-03 03:12:58 | `image(20261203-031259).webp` | Original bytes unavailable |
| 35 | 2026-12-03 03:13:29 | `image(20261203-031330).webp` | Original bytes unavailable |
