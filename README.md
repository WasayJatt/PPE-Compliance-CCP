# Real-Time Vision-Based PPE Compliance Monitoring (CCP) - Deliverable 1

Detection, tracking and violation pipeline: person / helmet / no_helmet / vest / no_vest ->
ByteTrack person tracking -> PPE-to-person association -> timed danger-zone alerts (one alert per worker per violation).

Hardware used for all results: see `runs/hardware.json` (written by `scripts/check_env.py`). Random seed: 0 everywhere.

## Setup (Windows / PowerShell)
```powershell
cd E:\Github\PPE-Compliance-CCP
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
python scripts\check_env.py           # GPU + versions -> runs\hardware.json
python -m tests.run_all               # unit tests for association / alert logic / MOT metrics
```
`requirements.lock.txt` holds the exact pinned versions of the environment that produced the results.

## Workflow
```powershell
# 1. data: download a public dataset in YOLO format into data\raw\<name>\ and edit configs\sources.yaml
$env:ROBOFLOW_API_KEY = "..."
python scripts\download_roboflow.py --workspace WS --project PROJ --version 1 --out data\raw\css

# 2. local data: record clips (see docs\labeling_guide.md), extract frames, pre-annotate, correct in CVAT/Roboflow
python scripts\extract_frames.py --video data\local\raw_clips\clipA.mp4 --clip clipA --every-sec 1.0
python scripts\extract_frames.py --video data\local\raw_clips\clipA.mp4 --clip clipA --every-sec 1.0 --preannotate runs\baseline\weights\best.pt

# 3. build the unified dataset + class-balance report (outputs\tables\class_balance.csv, outputs\figures\class_balance.png)
python scripts\prepare_dataset.py

# 4. train two detectors with an identical setup (resumable)
python scripts\train_queue.py --models yolo11m rtdetr-l --epochs 60 --imgsz 640
python scripts\train_queue.py --models yolo11s --epochs 30 --data data\processed\ppe_plain.yaml --tag _nobalance   # balance ablation

# 5. evaluate (mAP, per-class recall at the operating point, error dump) + speed + comparison
python scripts\evaluate.py --weights runs\yolo11m\weights\best.pt --split data\processed\lists\test_local.txt --dump-errors
python scripts\evaluate.py --weights runs\yolo11m\weights\best.pt --split data\processed\lists\test_public.txt
python scripts\benchmark_fps.py --weights runs\yolo11m\weights\best.pt --images data\processed\lists\test_all.txt
python scripts\compare_models.py --split test_local

# 6. zone, pipeline, demo video
python scripts\draw_zone.py --video data\local\raw_clips\clipD.mp4
python -m pipeline.run --source data\local\raw_clips\clipD.mp4 --weights runs\yolo11m\weights\best.pt --out outputs\videos\demo.mp4 --name demo
python -m pipeline.run ... --pose yolo11s-pose.pt --name demo_pose        # bonus: keypoint-based association

# 7. tracking metrics on the labelled clip (CVAT "MOT 1.1" export of PERSON tracks)
python scripts\eval_mot.py --video data\local\raw_clips\clipC.mp4 --gt data\local\clipC_mot\gt\gt.txt --weights runs\yolo11m\weights\best.pt --trackers bytetrack botsort
```

## Design (short)
- Classes: person, helmet, no_helmet, vest, no_vest. Held-out test = public test split + LOCAL test clip (never trained on).
- Imbalance: repeat-factor oversampling of rare-class images + mosaic augmentation; local frames oversampled.
- Detectors: YOLO11 (one-stage CNN) vs RT-DETR-L (transformer); same data/imgsz/epochs/seed/pretraining.
- Association: global one-to-one (Hungarian) assignment of PPE to persons, score = IoA x position prior x confidence;
  optional pose-keypoint regions (bonus).
- Tracking: ByteTrack (BoT-SORT compared) on person boxes; metrics implemented per CLEAR-MOT / IDF1 in `pipeline/mot_metrics.py`.
- Alerts: EMA smoothing with hysteresis, foot-point-in-polygon test, timer with gap tolerance, latch + re-arm,
  ID-switch duplicate suppression (`pipeline/violation.py`).

## Layout
`configs/` settings - `scripts/` data/train/eval tools - `pipeline/` runtime library (`python -m pipeline.run`) -
`tests/` unit tests - `outputs/` tables, figures, alerts, snapshots - `runs/` training runs - model weights (local-only, ignored) -
`docs/` labeling guide, technical-note outline, contributions.

## Licensing note
Ultralytics (YOLO11 / RT-DETR) is AGPL-3.0; this is an academic project. Datasets keep their own licences (see their pages).

## Privacy
No raw footage leaves the machine. Deliverable 1 saves raw person crops as alert snapshots under `outputs/snapshots/`
(local only - do not commit them); face blurring is added in Deliverable 2. Image and video files are ignored by Git
throughout the repository, including extracted frames and generated figures. The entire `data/` directory is also
local-only and ignored; download or prepare datasets separately.
