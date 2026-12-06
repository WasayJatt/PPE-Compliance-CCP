Your labeled local frames live here, one folder per clip:

  data/local/<clip>/images/*.jpg
  data/local/<clip>/labels/*.txt        (YOLO format, class ids 0..4 = person, helmet, no_helmet, vest, no_vest)
  data/local/raw_clips/*.mp4            (raw phone videos - keep out of git if large)

This folder IS committed (the brief asks you to submit the labeled local subset).
Assign clips to train / val / test in configs/sources.yaml (split by clip, never by frame).
