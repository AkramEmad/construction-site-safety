# Construction Site PPE Detection

Deep learning project that detects personal protective equipment and safety violations on construction sites. YOLOv8 is trained on a 10-class dataset and compared with pretrained Faster R-CNN and SSD.

## Classes

Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Cone, Safety Vest, machinery, vehicle.

## What is in this folder

- `ppe_detection_camera.py` — live camera detection and compliance charts
- `train_and_compare_ppe_models.py` — train YOLOv8 and compare it with Faster R-CNN and SSD
- `check_and_fix_labels.py` — check YOLO label files
- `data.yaml` — dataset config
- `results/` — training curves, confusion matrix, and camera charts
- `docs/` — report and research poster

The dataset images and model weights (`.pt`) are not included. Each file here is under GitHub’s 25 MB upload limit. The full Construction Site Safety dataset is on Roboflow: https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety

Place the dataset in a `css-data` folder next to `data.yaml` before training. Base weights can be downloaded with `yolo` (`yolov8n.pt`).
