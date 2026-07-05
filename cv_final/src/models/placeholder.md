Place trained model .pt files here before building the Docker image.

Expected files:
  yolo26l_finetune.pt   (primary, weight 10) — train with: python cv/train/train.py --model yolo26l
  yolo11l_finetune.pt   (secondary, weight 8) — train with: python cv/train/train.py --model yolo11l
  yolov8m_finetune.pt   (tertiary, weight 5) — train with: python cv/train/train.py --model yolov8m
  rtdetr-l.pt           (optional transformer, weight 6) — download from ultralytics

At least one file is required for the server to start.
