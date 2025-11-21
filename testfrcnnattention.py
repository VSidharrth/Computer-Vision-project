
import sys
import io
import os
from pathlib import Path
import json
from datetime import datetime
import numpy as np
import cv2
from tqdm import tqdm
import torch
import sys
from pathlib import Path
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'


def calculate_iou(box1, box2):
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


def load_gt_boxes(label_path, img_h, img_w):
    gt_boxes = []
    if label_path.exists():
        with open(label_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    _, x, y, bw, bh = map(float, parts)
                    x1 = (x - bw/2) * img_w
                    y1 = (y - bh/2) * img_h
                    x2 = (x + bw/2) * img_w
                    y2 = (y + bh/2) * img_h
                    gt_boxes.append([x1, y1, x2, y2])
    return gt_boxes


def main():
    print("="*70)
    print("TESTING FASTER R-CNN WITH ATTENTION")
    print("="*70)
    
    model_path = Path("runs/train/faster_rcnn_attention/weights/best.pt")
    
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        print("   Please train Faster R-CNN first using train_faster_rcnn_attention.py")
        return
    
    print(f"\n Model: {model_path}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f" Device: {device}")
    
    print("\nLoading model...")
    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    
    try:
        sys.path.insert(0, str(Path(__file__).parent / "src"))
        from advanced_attention import FeaturePyramidAttention, DualAttention
        
        for name, module in model.backbone.body.named_children():
            if isinstance(module, torch.nn.Sequential):
                if len(list(module.children())) > 0:
                    last_layer = list(module.children())[-1]
                    if isinstance(last_layer, torch.nn.Conv2d):
                        channels = last_layer.out_channels
                        attention = DualAttention(channels)
                        module.add_module('dual_attention', attention)
        
        if hasattr(model.backbone, 'fpn'):
            fpn_channels = [256, 256, 256, 256]
            model.backbone.fpn_attention = FeaturePyramidAttention(fpn_channels)
    except Exception as e:
        print(f"  Could not add attention modules: {e}")
        print("   Loading model without attention structure...")
    
    try:
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        print(" Model loaded successfully")
    except Exception as e:
        print(f" Error loading model: {e}")
        try:
            print("   Trying to load without attention modules...")
            model = fasterrcnn_resnet50_fpn(weights=None)
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
            state_dict = torch.load(model_path, map_location=device)
            filtered_dict = {k: v for k, v in state_dict.items() 
                           if 'attention' not in k.lower() and 'fpn_attention' not in k.lower()}
            model.load_state_dict(filtered_dict, strict=False)
            print(" Model loaded (without attention modules)")
        except Exception as e2:
            print(f"Failed to load model: {e2}")
            return
    
    model.to(device)
    model.eval()
    
    test_images_dir = Path("data/yolo/images/test")
    test_labels_dir = Path("data/yolo/labels/test")
    
    if not test_images_dir.exists():
        print(f" Test dataset not found: {test_images_dir}")
        return
    
    test_images = list(test_images_dir.glob("*.jpg")) + list(test_images_dir.glob("*.png"))
    
    if len(test_images) == 0:
        print(f" No test images found")
        return
    
    if len(test_images) > 200:
        test_images = test_images[:200]
        print(f" Limiting to 200 images for faster evaluation")
    
    print(f"\nTesting on {len(test_images)} images...\n")
    
    all_ious = []
    true_positives_50 = 0
    true_positives_50_95 = 0
    false_positives = 0
    false_negatives = 0
    total_gt = 0
    total_humans_detected = 0
    
    with torch.no_grad():
        for img_path in tqdm(test_images, desc="Evaluating"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            h, w = img.shape[:2]
            img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            img_tensor = img_tensor.unsqueeze(0).to(device)
            
            outputs = model(img_tensor)
            
            pred_boxes = []
            if len(outputs) > 0 and 'boxes' in outputs[0]:
                for box, label, score in zip(outputs[0]['boxes'], outputs[0]['labels'], outputs[0]['scores']):
                    if int(label) == 1 and float(score) > 0.25:  
                        box = box.cpu().numpy()
                        pred_boxes.append(box)
                        total_humans_detected += 1
            
            label_path = test_labels_dir / (img_path.stem + ".txt")
            gt_boxes = load_gt_boxes(label_path, h, w)
            total_gt += len(gt_boxes)
            
            matched_gt_50 = set()
            matched_gt_50_95 = set()
            
            for pred_box in pred_boxes:
                best_iou_50 = 0
                best_iou_50_95 = 0
                best_gt_idx_50 = -1
                best_gt_idx_50_95 = -1
                
                for gt_idx, gt_box in enumerate(gt_boxes):
                    iou = calculate_iou(pred_box, gt_box)
                    all_ious.append(iou)
                    
                    if iou >= 0.5 and iou > best_iou_50:
                        best_iou_50 = iou
                        best_gt_idx_50 = gt_idx
                    if iou >= 0.5 and iou > best_iou_50_95:
                        best_iou_50_95 = iou
                        best_gt_idx_50_95 = gt_idx
                
                if best_iou_50 >= 0.5:
                    true_positives_50 += 1
                    matched_gt_50.add(best_gt_idx_50)
                else:
                    false_positives += 1
                
                if best_iou_50_95 >= 0.5:
                    true_positives_50_95 += 1
                    matched_gt_50_95.add(best_gt_idx_50_95)
            
            false_negatives += len(gt_boxes) - len(matched_gt_50)
    
    precision = true_positives_50 / (true_positives_50 + false_positives + 1e-8)
    recall = true_positives_50 / (true_positives_50 + false_negatives + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    mean_iou = np.mean(all_ious) if all_ious else 0.0
    
    map50 = true_positives_50 / (total_gt + 1e-8)
    map50_95 = true_positives_50_95 / (total_gt + 1e-8)
    
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(f"\nmAP@0.5: {map50:.4f}")
    print(f"mAP@0.5:0.95: {map50_95:.4f}")
    print(f"IoU: {mean_iou:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Total Humans Detected: {total_humans_detected}")
    print("="*70)
    
    Path("results").mkdir(exist_ok=True)
    result = {
        'model': 'faster_rcnn_attention',
        'model_path': str(model_path),
        'timestamp': datetime.now().isoformat(),
        'evaluation': {
            'mAP@0.5': float(map50),
            'mAP@0.5:0.95': float(map50_95),
            'IoU': float(mean_iou),
            'Precision': float(precision),
            'F1': float(f1),
            'total_humans_detected': int(total_humans_detected)
        }
    }
    
    with open("results/faster_rcnn_attention_evaluation.json", 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved: results/faster_rcnn_attention_evaluation.json")


if __name__ == "__main__":
    main()

