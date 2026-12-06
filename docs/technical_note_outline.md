# Technical note outline (3-4 pages)

1. Problem and requirements (3-4 lines).
2. Dataset: sources, remapping, dedupe/split-by-clip, local frames (count, how labeled, pre-annotation), class balance
   BEFORE/AFTER (outputs/figures/class_balance.png, outputs/tables/class_balance.csv), balancing method and justification
   (+ ablation table if run: runs *_nobalance).
3. Detector comparison: table (mAP50, mAP50-95, per-class recall at the operating point, precision, FPS, VRAM) from
   outputs/tables/comparison_*.csv + trade-off chart outputs/figures/tradeoff_*.png. State setup: seed, epochs, imgsz, GPU.
4. Chosen design and why (detector, thresholds from configs/thresholds.json, association, tracker, alert logic).
   Include: association rule + how overlapping workers are handled; association ablation box rule vs pose (if run).
5. Tracking results: MOTA / IDF1 / ID switches for ByteTrack vs BoT-SORT on the labelled clip (outputs/tables/mot_metrics.json).
6. Alert logic results on the scripted clip: planned events vs alerts, duplicates = 0, short crossing = no alert.
7. Error analysis: >= 8 cases from outputs/errors/<run>/<split>/<cause>/, sorted by cause, each with a proposed fix.
8. Acceptance check: person recall (>= 0.90 min, 0.95 target), no_helmet recall (>= 0.85 min, 0.92 target), on public AND local test.
9. Individual contributions (docs/CONTRIBUTIONS.md).
