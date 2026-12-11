import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from ultralytics import YOLO
from torchvision import models
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    f1_score
)

############################################
# DATASET PATH (MANUAL)
############################################
DATASET_PATH = "ppe_dataset"  # <-- path where you extracted the dataset
TRAIN_IMAGES = os.path.join(DATASET_PATH, "train", "images")
TEST_IMAGES = os.path.join(DATASET_PATH, "test", "images")


assert os.path.exists(TRAIN_IMAGES), "Train images folder not found"
assert os.path.exists(TEST_IMAGES), "Test images folder not found"

############################################
# METRIC HELPERS
############################################
VIOLATION_KEYWORDS = ["NO"]

def image_has_violation(labels):
    return any(any(v in lbl for v in VIOLATION_KEYWORDS) for lbl in labels)

def evaluate_yolo(preds, class_names):
    y_true, y_scores = [], []

    for p in preds:
        if p.boxes is None or len(p.boxes) == 0:
            y_true.append(0)
            y_scores.append(0.0)
            continue

        labels = [class_names[int(c)] for c in p.boxes.cls]
        scores = p.boxes.conf.cpu().numpy()

        y_true.append(int(image_has_violation(labels)))
        y_scores.append(scores.max())

    return np.array(y_true), np.array(y_scores)

# Store results for comparison
model_results = []

def plot_metrics(y_true, y_scores, model_name):
    y_pred = (y_scores >= 0.5).astype(int)

    f1 = f1_score(y_true, y_pred)

    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm).plot()
    plt.title(f"{model_name} – Confusion Matrix")
    plt.savefig(f"{model_name.replace(' ', '_')}_confusion_matrix.png")
    plt.close()

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{model_name} – ROC Curve")
    plt.legend()
    plt.savefig(f"{model_name.replace(' ', '_')}_roc_curve.png")
    plt.close()

    # Calculate additional metrics
    if cm.size == 4:  # 2x2 confusion matrix
        tn, fp, fn, tp = cm.ravel()
    elif cm.size == 1:  # Single value (all predictions same)
        if y_pred[0] == 0:
            tn, fp, fn, tp = len(y_true) - y_true.sum(), 0, y_true.sum(), 0
        else:
            tn, fp, fn, tp = 0, len(y_true) - y_true.sum(), 0, y_true.sum()
    else:
        # For multi-class or edge cases
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
    
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    # Store results
    model_results.append({
        'name': model_name,
        'f1': f1,
        'auc': roc_auc,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn
    })

    print(f"{model_name}")
    print(f"F1-score : {f1:.3f}")
    print(f"AUC      : {roc_auc:.3f}")
    print(f"Accuracy : {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall   : {recall:.3f}")
    print("-" * 30)

############################################
# MODEL 1 — YOLOv8 (TRAIN + TEST)
############################################
print("\n===== YOLOv8 =====")

yolo = YOLO("yolov8n.pt")


yolo.train(
    data=os.path.join(DATASET_PATH, "data.yaml"),
    epochs=30,
    imgsz=640,
    batch=16
)

yolo_preds = yolo.predict(TEST_IMAGES, conf=0.01)
class_names = yolo.names

y_true, y_scores = evaluate_yolo(yolo_preds, class_names)
plot_metrics(y_true, y_scores, "YOLOv8")

############################################
# MODEL 2 — Faster R-CNN (PRETRAINED TEST)
############################################
print("\n===== Faster R-CNN =====")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

faster_rcnn = models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
faster_rcnn.eval()
faster_rcnn.to(device)

y_true, y_scores = [], []

for img_name in os.listdir(TEST_IMAGES):
    img_path = os.path.join(TEST_IMAGES, img_name)
    img = plt.imread(img_path)
    if img.ndim == 2:  # grayscale to 3-channel
        img = np.stack([img]*3, axis=-1)
    img_tensor = torch.tensor(img / 255.0).permute(2, 0, 1).float().to(device)

    with torch.no_grad():
        output = faster_rcnn([img_tensor])[0]

    scores = output["scores"].cpu().numpy()
    y_scores.append(scores.max() if len(scores) > 0 else 0.0)
    y_true.append(int(len(scores) > 0))

plot_metrics(np.array(y_true), np.array(y_scores), "Faster R-CNN")

############################################
# MODEL 3 — SSD (PRETRAINED TEST)
############################################
print("\n===== SSD =====")

ssd = models.detection.ssd300_vgg16(pretrained=True)
ssd.eval()
ssd.to(device)

y_true, y_scores = [], []

for img_name in os.listdir(TEST_IMAGES):
    img_path = os.path.join(TEST_IMAGES, img_name)
    img = plt.imread(img_path)
    if img.ndim == 2:
        img = np.stack([img]*3, axis=-1)
    img_tensor = torch.tensor(img / 255.0).permute(2, 0, 1).float().to(device)

    with torch.no_grad():
        output = ssd([img_tensor])[0]

    scores = output["scores"].cpu().numpy()
    y_scores.append(scores.max() if len(scores) > 0 else 0.0)
    y_true.append(int(len(scores) > 0))

plot_metrics(np.array(y_true), np.array(y_scores), "SSD")

############################################
# MODEL COMPARISON TABLE
############################################
print("\n" + "=" * 80)
print("مقارنة شاملة بين النماذج الثلاثة / COMPREHENSIVE MODEL COMPARISON")
print("=" * 80)
print()

if len(model_results) > 0:
    print(f"{'Model':<20} {'F1-Score':<12} {'AUC':<12} {'Accuracy':<12} {'Precision':<12} {'Recall':<12}")
    print("-" * 80)
    
    for result in model_results:
        print(f"{result['name']:<20} {result['f1']:<12.3f} {result['auc']:<12.3f} "
              f"{result['accuracy']:<12.3f} {result['precision']:<12.3f} {result['recall']:<12.3f}")
    
    print("\n" + "-" * 80)
    print("تفاصيل Confusion Matrix / Confusion Matrix Details:")
    print("-" * 80)
    for result in model_results:
        print(f"\n{result['name']}:")
        print(f"  True Positives (TP):  {result['tp']}")
        print(f"  True Negatives (TN):  {result['tn']}")
        print(f"  False Positives (FP): {result['fp']}")
        print(f"  False Negatives (FN): {result['fn']}")
    
    print("\n" + "=" * 80)
    print("ملخص الاختلافات الرئيسية / Key Differences Summary:")
    print("=" * 80)
    print("""
1. YOLOv8:
   - نموذج حديث ومحسّن للكشف عن الكائنات
   - Modern and optimized object detection model
   - تم تدريبه على بيانات PPE المخصصة
   - Trained on custom PPE dataset
   - سريع ودقيق
   - Fast and accurate

2. Faster R-CNN:
   - نموذج كلاسيكي قوي للكشف عن الكائنات
   - Classic powerful object detection model
   - يستخدم Region Proposal Network
   - Uses Region Proposal Network
   - دقيق لكن أبطأ من YOLO
   - Accurate but slower than YOLO
   - تم استخدام نموذج مُدرّب مسبقاً على COCO
   - Uses pretrained model on COCO dataset

3. SSD (Single Shot Detector):
   - نموذج سريع للكشف في خطوة واحدة
   - Fast single-shot detection model
   - توازن جيد بين السرعة والدقة
   - Good balance between speed and accuracy
   - تم استخدام نموذج مُدرّب مسبقاً على COCO
   - Uses pretrained model on COCO dataset
""")

print("\nAll models evaluated successfully.")
print("=" * 80)

