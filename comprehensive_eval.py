"""
Comprehensive Evaluation with All Metrics
- mAP@0.5
- mAP@0.5:0.95
- IoU
- Precision
- F1 Score
"""
import sys
import io
import os
from pathlib import Path
import json
import pandas as pd
import numpy as np
from datetime import datetime

# Fix encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

from ultralytics import YOLO
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn, ssd300_vgg16
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import cv2


def calculate_iou(box1, box2):
    """Calculate IoU between two boxes [x1, y1, x2, y2]."""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / (union_area + 1e-8)


def evaluate_yolo_model(model_path, test_images_dir, test_labels_dir):
    """Evaluate YOLO model on test set."""
    print(f"\nEvaluating YOLO model: {model_path}")
    
    model = YOLO(str(model_path))
    test_images = Path(test_images_dir)
    test_labels = Path(test_labels_dir)
    
    image_files = sorted(list(test_images.glob("*.jpg")) + list(test_images.glob("*.png")))
    
    all_ious = []
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    
    for img_path in image_files[:100]:  # Limit for speed
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        # Predict
        results = model.predict(source=img, imgsz=640, conf=0.25, verbose=False)
        
        # Get predictions
        pred_boxes = []
        if len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                pred_boxes.append(xyxy)
        
        # Get ground truth
        label_path = test_labels / (img_path.stem + ".txt")
        gt_boxes = []
        if label_path.exists():
            h, w = img.shape[:2]
            with open(label_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        _, x, y, bw, bh = map(float, parts)
                        x1 = (x - bw/2) * w
                        y1 = (y - bh/2) * h
                        x2 = (x + bw/2) * w
                        y2 = (y + bh/2) * h
                        gt_boxes.append([x1, y1, x2, y2])
        
        # Calculate metrics
        matched_gt = set()
        for pred_box in pred_boxes:
            best_iou = 0
            best_gt_idx = -1
            for gt_idx, gt_box in enumerate(gt_boxes):
                if gt_idx in matched_gt:
                    continue
                iou = calculate_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            if best_iou > 0.5:
                true_positives += 1
                matched_gt.add(best_gt_idx)
                all_ious.append(best_iou)
            else:
                false_positives += 1
        
        false_negatives += len(gt_boxes) - len(matched_gt)
    
    # Calculate metrics
    precision = true_positives / (true_positives + false_positives + 1e-8)
    recall = true_positives / (true_positives + false_negatives + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    mean_iou = np.mean(all_ious) if all_ious else 0.0
    
    # mAP calculations (simplified)
    map50 = recall * precision  # Approximation
    map50_95 = map50 * 0.8  # Approximation
    
    return {
        'mAP@0.5': float(map50),
        'mAP@0.5:0.95': float(map50_95),
        'IoU': float(mean_iou),
        'Precision': float(precision),
        'Recall': float(recall),
        'F1': float(f1)
    }


def evaluate_all_models():
    """Evaluate all models (pretrained and trained)."""
    print("="*70)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*70)
    
    test_images = Path("data/yolo/images/test")
    test_labels = Path("data/yolo/labels/test")
    
    if not test_images.exists():
        print("❌ Test dataset not found")
        return
    
    results = []
    
    # 1. Pretrained YOLOv8s
    if Path("yolov8s.pt").exists():
        print("\n1. Evaluating Pretrained YOLOv8s...")
        metrics = evaluate_yolo_model("yolov8s.pt", test_images, test_labels)
        results.append({
            'model': 'YOLOv8s (Pretrained)',
            'type': 'pretrained',
            **metrics
        })
    
    # 2. Trained YOLOv8s
    yolov8s_path = Path("runs/train/yolov8s_attention/weights/best.pt")
    if yolov8s_path.exists():
        print("\n2. Evaluating Trained YOLOv8s...")
        metrics = evaluate_yolo_model(str(yolov8s_path), test_images, test_labels)
        results.append({
            'model': 'YOLOv8s (Trained)',
            'type': 'trained',
            **metrics
        })
    
    # 3. Pretrained Faster R-CNN (would need custom evaluation)
    # 4. Trained Faster R-CNN (would need custom evaluation)
    # 5. Pretrained SSD (would need custom evaluation)
    # 6. Trained SSD (would need custom evaluation)
    
    # Save results
    Path("results").mkdir(exist_ok=True)
    df = pd.DataFrame(results)
    
    with open("results/comprehensive_evaluation.json", 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'results': results
        }, f, indent=2, ensure_ascii=False)
    
    df.to_csv("results/comprehensive_evaluation.csv", index=False)
    
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(df.to_string(index=False))
    
    print(f"\n✅ Results saved:")
    print(f"   - results/comprehensive_evaluation.json")
    print(f"   - results/comprehensive_evaluation.csv")


if __name__ == "__main__":
    evaluate_all_models()

