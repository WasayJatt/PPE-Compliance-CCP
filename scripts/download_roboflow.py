"""Download a Roboflow Universe dataset in YOLO format. Needs a free API key: set ROBOFLOW_API_KEY.
  $env:ROBOFLOW_API_KEY = "xxxx"
  python scripts/download_roboflow.py --workspace WS --project PROJECT --version 1 --out data/raw/css
(Copy workspace/project/version from the dataset's Universe page -> Download -> YOLOv8 -> 'show download code'.)
Or download the zip manually in 'YOLOv8' format and unzip it into data/raw/<name>/."""
import argparse, os
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--workspace", required=True)
ap.add_argument("--project", required=True)
ap.add_argument("--version", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--format", default="yolov8")
a = ap.parse_args()
key = os.environ.get("ROBOFLOW_API_KEY")
if not key:
    raise SystemExit("Set ROBOFLOW_API_KEY first (free key from roboflow.com -> Settings -> API).")
from roboflow import Roboflow
ds = Roboflow(api_key=key).workspace(a.workspace).project(a.project).version(a.version).download(
    a.format, location=str(Path(a.out)))
print("downloaded to", ds.location)
