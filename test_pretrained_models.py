
import sys
import io
import os
from pathlib import Path
import json
import pandas as pd
from datetime import datetime

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

from ultralytics import YOLO
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn, ssd300_vgg16
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import cv2
import numpy as np
from tqdm import tqdm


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


def test_yolov8s_pretrained(test_images_dir, test_labels_dir):
    """Test pretrained YOLOv8s directly on test dataset."""
    print("\n" + "="*70)
    print("TESTING YOLOv8s (PRETRAINED - NO TRAINING)")
    print("="*70)
    
    try:
        model = YOLO("yolov8s.pt")  
        print(" YOLOv8s model loaded")
    except Exception as e:
        print(f" Could not load YOLOv8s: {e}")
        print("   Trying to download...")
        try:
            model = YOLO("yolov8s.pt")  
            print(" YOLOv8s downloaded and loaded")
        except Exception as e2:
            print(f" Failed to load YOLOv8s: {e2}")
            return None
    test_images = list(Path(test_images_dir).glob("*.jpg")) + list(Path(test_images_dir).glob("*.png"))
    
    if len(test_images) == 0:
        print(f" No test images found in {test_images_dir}")
        return None
    
    if len(test_images) > 600:
        print(f"  Limiting to first 500 images (out of {len(test_images)}) for faster testing")
        test_images = test_images[:500]
    
    print(f"Testing on {len(test_images)} images...")
    
    all_ious = []
    true_positives_50 = 0
    true_positives_95 = 0
    false_positives = 0
    false_negatives = 0
    total_gt = 0
    human_detections_count = 0
    
    for img_path in tqdm(test_images, desc="Processing"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        h, w = img.shape[:2]
        
        results = model.predict(source=img, imgsz=640, conf=0.25, verbose=False)
        
        pred_boxes = []
        for box in (results[0].boxes if len(results) > 0 and results[0].boxes is not None else []):
            if int(box.cls[0]) == 0:  
                xyxy = box.xyxy[0].cpu().numpy()
                pred_boxes.append(xyxy)
                human_detections_count += 1
        
        label_path = Path(test_labels_dir) / (img_path.stem + ".txt")
        gt_boxes = []
        if label_path.exists():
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
        
        total_gt += len(gt_boxes)
        
        matched_gt_50 = set()
        matched_gt_95 = set()
        
        for pred_box in pred_boxes:
            best_iou_50 = 0
            best_iou_95 = 0
            best_gt_idx_50 = -1
            best_gt_idx_95 = -1
            
            for gt_idx, gt_box in enumerate(gt_boxes):
                iou = calculate_iou(pred_box, gt_box)
                all_ious.append(iou)
                
                if iou > best_iou_50 and gt_idx not in matched_gt_50:
                    best_iou_50 = iou
                    best_gt_idx_50 = gt_idx
                
                if iou > best_iou_95 and gt_idx not in matched_gt_95:
                    best_iou_95 = iou
                    best_gt_idx_95 = gt_idx
            
            if best_iou_50 >= 0.5:
                true_positives_50 += 1
                matched_gt_50.add(best_gt_idx_50)
            else:
                false_positives += 1
            
            if best_iou_95 >= 0.5:
                true_positives_95 += 1
                matched_gt_95.add(best_gt_idx_95)
        
        false_negatives += len(gt_boxes) - len(matched_gt_50)
    
    precision = true_positives_50 / (true_positives_50 + false_positives + 1e-8)
    recall = true_positives_50 / (true_positives_50 + false_negatives + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    mean_iou = np.mean(all_ious) if all_ious else 0.0
    
    map50 = true_positives_50 / (total_gt + 1e-8)
    map50_95 = true_positives_95 / (total_gt + 1e-8)
    
    print(f"\n Results:")
    print(f"   mAP@0.5: {map50:.4f}")
    print(f"   mAP@0.5:0.95: {map50_95:.4f}")
    print(f"   IoU: {mean_iou:.4f}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall: {recall:.4f}")
    print(f"   F1: {f1:.4f}")
    print(f"   Total Human Detections: {human_detections_count}")
    
    return {
        'model': 'YOLOv8s (Pretrained)',
        'mAP@0.5': map50,
        'mAP@0.5:0.95': map50_95,
        'IoU': mean_iou,
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'human_detections': human_detections_count,
        'type': 'pretrained_no_training'
    }


def test_faster_rcnn_pretrained(test_images_dir, test_labels_dir):
    """Test pretrained Faster R-CNN directly on test dataset."""
    print("\n" + "="*70)
    print("TESTING FASTER R-CNN (PRETRAINED - NO TRAINING)")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        model = fasterrcnn_resnet50_fpn(weights='DEFAULT')
    except:
        try:
            model = fasterrcnn_resnet50_fpn(pretrained=True)
        except:
            print("Could not load pretrained Faster R-CNN")
            return None
    
    model.to(device)
    model.eval()
    
    test_images = list(Path(test_images_dir).glob("*.jpg")) + list(Path(test_images_dir).glob("*.png"))
    
    if len(test_images) == 0:
        print(f" No test images found in {test_images_dir}")
        return None
    
    if len(test_images) > 600:
        print(f"  Limiting to first 200 images (out of {len(test_images)}) for faster testing")
        test_images = test_images[:200]
    
    print(f"Testing on {len(test_images)} images...")
    
    all_ious = []
    true_positives_50 = 0
    true_positives_95 = 0
    false_positives = 0
    false_negatives = 0
    total_gt = 0
    human_detections_count = 0
    
    with torch.no_grad():
        for img_path in tqdm(test_images, desc="Processing"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img_rgb.shape[:2]
            
            img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
            img_tensor = img_tensor.unsqueeze(0).to(device)
            
            try:
                predictions = model(img_tensor)
                pred_boxes = predictions[0]['boxes'].cpu().numpy()
                pred_labels = predictions[0]['labels'].cpu().numpy()
                pred_scores = predictions[0]['scores'].cpu().numpy()
            except:
                continue
            
            human_boxes = []
            for box, label, score in zip(pred_boxes, pred_labels, pred_scores):
                if int(label) == 1 and score >= 0.25: 
                    human_boxes.append(box)
                    human_detections_count += 1
            
            label_path = Path(test_labels_dir) / (img_path.stem + ".txt")
            gt_boxes = []
            if label_path.exists():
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
            
            total_gt += len(gt_boxes)
            
            matched_gt_50 = set()
            matched_gt_95 = set()
            
            for pred_box in human_boxes:
                best_iou_50 = 0
                best_iou_95 = 0
                best_gt_idx_50 = -1
                best_gt_idx_95 = -1
                
                for gt_idx, gt_box in enumerate(gt_boxes):
                    iou = calculate_iou(pred_box, gt_box)
                    all_ious.append(iou)
                    
                    if iou > best_iou_50 and gt_idx not in matched_gt_50:
                        best_iou_50 = iou
                        best_gt_idx_50 = gt_idx
                    
                    if iou > best_iou_95 and gt_idx not in matched_gt_95:
                        best_iou_95 = iou
                        best_gt_idx_95 = gt_idx
                
                if best_iou_50 >= 0.5:
                    true_positives_50 += 1
                    matched_gt_50.add(best_gt_idx_50)
                else:
                    false_positives += 1
                
                if best_iou_95 >= 0.5:
                    true_positives_95 += 1
                    matched_gt_95.add(best_gt_idx_95)
            
            false_negatives += len(gt_boxes) - len(matched_gt_50)
    
    precision = true_positives_50 / (true_positives_50 + false_positives + 1e-8)
    recall = true_positives_50 / (true_positives_50 + false_negatives + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    mean_iou = np.mean(all_ious) if all_ious else 0.0
    
    map50 = true_positives_50 / (total_gt + 1e-8)
    map50_95 = true_positives_95 / (total_gt + 1e-8)
    
    print(f"\n Results:")
    print(f"   mAP@0.5: {map50:.4f}")
    print(f"   mAP@0.5:0.95: {map50_95:.4f}")
    print(f"   IoU: {mean_iou:.4f}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall: {recall:.4f}")
    print(f"   F1: {f1:.4f}")
    print(f"   Total Human Detections: {human_detections_count}")
    
    return {
        'model': 'Faster R-CNN (Pretrained)',
        'mAP@0.5': map50,
        'mAP@0.5:0.95': map50_95,
        'IoU': mean_iou,
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'human_detections': human_detections_count,
        'type': 'pretrained_no_training'
    }


def test_ssd_pretrained(test_images_dir, test_labels_dir):
    """Test pretrained SSD directly on test dataset."""
    print("\n" + "="*70)
    print("TESTING SSD (PRETRAINED - NO TRAINING)")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        try:
            model = ssd300_vgg16(weights='DEFAULT')
        except:
            model = ssd300_vgg16(pretrained=True)
    except Exception as e:
        print(f"  Could not load SSD300: {e}")
        try:
            from torchvision.models.detection import ssdlite320_mobilenet_v3_large
            try:
                model = ssdlite320_mobilenet_v3_large(weights='DEFAULT')
            except:
                model = ssdlite320_mobilenet_v3_large(pretrained=True)
        except:
            print(" Could not load pretrained SSD")
            return None
    
    model.to(device)
    model.eval()
    
    test_images = list(Path(test_images_dir).glob("*.jpg")) + list(Path(test_images_dir).glob("*.png"))
    
    if len(test_images) == 0:
        print(f" No test images found in {test_images_dir}")
        return None
    
    if len(test_images) > 600:
        print(f"  Limiting to first 200 images (out of {len(test_images)}) for faster testing")
        test_images = test_images[:200]
    
    print(f"Testing on {len(test_images)} images...")
    
    all_ious = []
    true_positives_50 = 0
    true_positives_95 = 0
    false_positives = 0
    false_negatives = 0
    total_gt = 0
    human_detections_count = 0
    
    with torch.no_grad():
        for img_path in tqdm(test_images, desc="Processing"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img_rgb.shape[:2]
            
            img_resized = cv2.resize(img_rgb, (300, 300))
            img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
            img_tensor = img_tensor.unsqueeze(0).to(device)
            
            try:
                predictions = model(img_tensor)
                pred_boxes = predictions[0]['boxes'].cpu().numpy()
                pred_labels = predictions[0]['labels'].cpu().numpy()
                pred_scores = predictions[0]['scores'].cpu().numpy()
            except:
                continue
            
            scale_x = w / 300
            scale_y = h / 300
            
            human_boxes = []
            for box, label, score in zip(pred_boxes, pred_labels, pred_scores):
                if int(label) == 1 and score >= 0.25:  
                    scaled_box = [
                        box[0] * scale_x,
                        box[1] * scale_y,
                        box[2] * scale_x,
                        box[3] * scale_y
                    ]
                    human_boxes.append(scaled_box)
                    human_detections_count += 1
            
            label_path = Path(test_labels_dir) / (img_path.stem + ".txt")
            gt_boxes = []
            if label_path.exists():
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
            
            total_gt += len(gt_boxes)
            
            matched_gt_50 = set()
            matched_gt_95 = set()
            
            for pred_box in human_boxes:
                best_iou_50 = 0
                best_iou_95 = 0
                best_gt_idx_50 = -1
                best_gt_idx_95 = -1
                
                for gt_idx, gt_box in enumerate(gt_boxes):
                    iou = calculate_iou(pred_box, gt_box)
                    all_ious.append(iou)
                    
                    if iou > best_iou_50 and gt_idx not in matched_gt_50:
                        best_iou_50 = iou
                        best_gt_idx_50 = gt_idx
                    
                    if iou > best_iou_95 and gt_idx not in matched_gt_95:
                        best_iou_95 = iou
                        best_gt_idx_95 = gt_idx
                
                if best_iou_50 >= 0.5:
                    true_positives_50 += 1
                    matched_gt_50.add(best_gt_idx_50)
                else:
                    false_positives += 1
                
                if best_iou_95 >= 0.5:
                    true_positives_95 += 1
                    matched_gt_95.add(best_gt_idx_95)
            
            false_negatives += len(gt_boxes) - len(matched_gt_50)
    
    precision = true_positives_50 / (true_positives_50 + false_positives + 1e-8)
    recall = true_positives_50 / (true_positives_50 + false_negatives + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    mean_iou = np.mean(all_ious) if all_ious else 0.0
    
    map50 = true_positives_50 / (total_gt + 1e-8)
    map50_95 = true_positives_95 / (total_gt + 1e-8)
    
    print(f"\n Results:")
    print(f"   mAP@0.5: {map50:.4f}")
    print(f"   mAP@0.5:0.95: {map50_95:.4f}")
    print(f"   IoU: {mean_iou:.4f}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall: {recall:.4f}")
    print(f"   F1: {f1:.4f}")
    print(f"   Total Human Detections: {human_detections_count}")
    
    return {
        'model': 'SSD (Pretrained)',
        'mAP@0.5': map50,
        'mAP@0.5:0.95': map50_95,
        'IoU': mean_iou,
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'human_detections': human_detections_count,
        'type': 'pretrained_no_training'
    }


def main():
    print("="*70)
    print("TESTING PRETRAINED MODELS (NO TRAINING)")
    print("="*70)
    print("\nThese models are tested directly on the test dataset")
    print("without any training. They detect only humans.\n")
    
    test_images = Path("data/yolo/images/test")
    test_labels = Path("data/yolo/labels/test")
    
    if not test_images.exists():
        print(f"Test dataset not found: {test_images}")
        return
    
    results = []
    
    result = test_yolov8s_pretrained(test_images, test_labels)
    if result:
        results.append(result)
    
    result = test_faster_rcnn_pretrained(test_images, test_labels)
    if result:
        results.append(result)
    
    result = test_ssd_pretrained(test_images, test_labels)
    if result:
        results.append(result)
    
    if not results:
        print("\n No models tested successfully!")
        return
    
    df = pd.DataFrame(results)
    Path("results").mkdir(exist_ok=True)
    
    df.to_csv("results/pretrained_test_results.csv", index=False)
    
    with open("results/pretrained_test_results.json", 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'note': 'Models tested directly without training',
            'results': results
        }, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*70)
    print("PRETRAINED MODELS TEST RESULTS")
    print("="*70)
    print("\n" + df.to_string(index=False))
    
    print("\n Results saved:")
    print("   - results/pretrained_test_results.csv")
    print("   - results/pretrained_test_results.json")
    
    print("\n All models detect only humans (filtered other objects)")


if __name__ == "__main__":
    main()

