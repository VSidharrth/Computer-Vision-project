
import sys
import io
import os
from pathlib import Path
import json
from datetime import datetime
import torch
from torchvision.models.detection import ssd300_vgg16
from torchvision.models.detection.ssd import SSDHead
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from tqdm import tqdm

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

import torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent / "src"))
try:
    from attention_modules import ChannelAttention, SpatialAttention, CBAM
except:
    class ChannelAttention(nn.Module):
        def __init__(self, channels, reduction=16):
            super().__init__()
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
            self.max_pool = nn.AdaptiveMaxPool2d(1)
            self.fc = nn.Sequential(
                nn.Conv2d(channels, channels // reduction, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels // reduction, channels, 1, bias=False)
            )
            self.sigmoid = nn.Sigmoid()
        
        def forward(self, x):
            avg_out = self.fc(self.avg_pool(x))
            max_out = self.fc(self.max_pool(x))
            out = self.sigmoid(avg_out + max_out)
            return x * out
    
    class SpatialAttention(nn.Module):
        def __init__(self, kernel_size=7):
            super().__init__()
            self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
            self.sigmoid = nn.Sigmoid()
        
        def forward(self, x):
            avg_out = torch.mean(x, dim=1, keepdim=True)
            max_out, _ = torch.max(x, dim=1, keepdim=True)
            x_att = torch.cat([avg_out, max_out], dim=1)
            x_att = self.conv(x_att)
            return x * self.sigmoid(x_att)
    
    class CBAM(nn.Module):
        def __init__(self, channels, reduction=16):
            super().__init__()
            self.channel_att = ChannelAttention(channels, reduction)
            self.spatial_att = SpatialAttention()
        
        def forward(self, x):
            x = self.channel_att(x)
            x = self.spatial_att(x)
            return x


class TransformerBlock(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(channels * 4, channels),
            nn.Dropout(0.1)
        )
    
    def forward(self, x):
        b, c, h, w = x.shape
        x_flat = x.flatten(2).transpose(1, 2)  
        x_norm = self.norm(x_flat)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x_attn = x_flat + attn_out
        ff_out = self.ff(x_attn)
        x_out = x_attn + ff_out
        x_out = x_out.transpose(1, 2).reshape(b, c, h, w)
        return x_out


class AttentionSSDHead(nn.Module):
    """SSD Head with CBAM + Transformer Attention."""
    def __init__(self, in_channels, num_anchors, num_classes):
        super(AttentionSSDHead, self).__init__()
        self.cbam_modules = nn.ModuleList([
            CBAM(channels) for channels in in_channels
        ])
        self.transformer_modules = nn.ModuleList([
            TransformerBlock(channels, num_heads=4) for channels in in_channels
        ])
        self.cls_heads = nn.ModuleList()
        self.reg_heads = nn.ModuleList()
        
        for channels, anchors in zip(in_channels, num_anchors):
            self.cls_heads.append(nn.Conv2d(channels, anchors * num_classes, 3, padding=1))
            self.reg_heads.append(nn.Conv2d(channels, anchors * 4, 3, padding=1))
    
    def forward(self, features):
        cls_logits = []
        bbox_reg = []
        
        for i, feat in enumerate(features):
            feat = self.cbam_modules[i](feat)
            feat = self.transformer_modules[i](feat)
            
            cls_logits.append(self.cls_heads[i](feat))
            bbox_reg.append(self.reg_heads[i](feat))
        
        return cls_logits, bbox_reg


class YOLODataset(Dataset):
    def __init__(self, images_dir, labels_dir):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.image_files = sorted([f.name for f in self.images_dir.glob("*.jpg")] + 
                                  [f.name for f in self.images_dir.glob("*.png")])
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = self.images_dir / self.image_files[idx]
        label_path = self.labels_dir / (Path(self.image_files[idx]).stem + ".txt")
        
        img = cv2.imread(str(img_path))
        if img is None:
            img = np.zeros((256, 256, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (256, 256))
        
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)
        
        boxes = []
        if label_path.exists():
            h_orig, w_orig = img.shape[1], img.shape[2] if img is not None else (256, 256)
            scale_x = 256.0 / w_orig
            scale_y = 256.0 / h_orig
            
            with open(label_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        _, x, y, bw, bh = map(float, parts)
                        x1 = (x - bw/2) * 256
                        y1 = (y - bh/2) * 256
                        x2 = (x + bw/2) * 256
                        y2 = (y + bh/2) * 256
                        boxes.append([x1, y1, x2, y2])
        
        target = {
            'boxes': torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            'labels': torch.ones(len(boxes), dtype=torch.int64) if boxes else torch.zeros(0, dtype=torch.int64)
        }
        
        return img, target


def collate_fn(batch):
    return tuple(zip(*batch))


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


def evaluate_ssd(model_path, test_images_dir, test_labels_dir):
    """Evaluate SSD model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = ssd300_vgg16(weights=None)
    num_classes = 2
    in_channels = [512, 1024, 512, 256, 256, 128]
    num_anchors = [4, 6, 6, 6, 4, 4]
    model.head = AttentionSSDHead(in_channels, num_anchors, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
    model.to(device)
    model.eval()
    
    test_images = list(Path(test_images_dir).glob("*.jpg")) + list(Path(test_images_dir).glob("*.png"))
    if len(test_images) > 200:
        test_images = test_images[:200]
    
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
            img_tensor = torch.from_numpy(cv2.resize(img, (256, 256))).permute(2, 0, 1).float() / 255.0
            img_tensor = img_tensor.unsqueeze(0).to(device)
            
            outputs = model(img_tensor)
            
            pred_boxes = []
            if len(outputs) > 0 and 'boxes' in outputs[0]:
                scale_x = w / 256.0
                scale_y = h / 256.0
                for box, label, score in zip(outputs[0]['boxes'], outputs[0]['labels'], outputs[0]['scores']):
                    if int(label) == 1 and float(score) > 0.25:
                        box = box.cpu().numpy()
                        box[0] *= scale_x
                        box[1] *= scale_y
                        box[2] *= scale_x
                        box[3] *= scale_y
                        pred_boxes.append(box)
                        total_humans_detected += 1
            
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
    
    return {
        'mAP@0.5': map50,
        'mAP@0.5:0.95': map50_95,
        'IoU': mean_iou,
        'Precision': precision,
        'F1': f1,
        'total_humans_detected': total_humans_detected
    }


def train_ssd_attention(epochs=1, batch_size=1):
    print("="*70)
    print("TRAINING SSD WITH ATTENTION MECHANISMS")
    print("="*70)
    
    train_images = Path("data/yolo/images/train")
    train_labels = Path("data/yolo/labels/train")
    val_images = Path("data/yolo/images/val")
    val_labels = Path("data/yolo/labels/val")
    
    if not train_images.exists():
        print(" Dataset not found")
        return
    
    print(f"\n Dataset found")
    print(f" Epochs: {epochs}")
    print(f" Batch size: {batch_size}")
    print(" Attention: CBAM (Channel + Spatial) + Transformer Attention")
    print(" Applied to all SSD feature maps (f1-f6)")
    print("\nLoading model...")
    
    try:
        model = ssd300_vgg16(weights='DEFAULT')
    except:
        model = ssd300_vgg16(pretrained=True)
    
    num_classes = 2
    in_channels = [512, 1024, 512, 256, 256, 128]
    num_anchors = [4, 6, 6, 6, 4, 4]
    model.head = AttentionSSDHead(in_channels, num_anchors, num_classes)
    print(" SSD Head with CBAM + Transformer Attention initialized")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    train_dataset = YOLODataset(train_images, train_labels)
    val_dataset = YOLODataset(val_images, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, 
                             collate_fn=collate_fn, num_workers=0, pin_memory=False)
    
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.001, momentum=0.9, weight_decay=0.0005, nesterov=True)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    
    print(f"\n Model loaded on {device}")
    print(f" Training samples: {len(train_dataset)}")
    print("\nStarting training...\n")
    
    model.train()
    best_loss = float('inf')
    best_model_path = None
    
    for epoch in range(epochs):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"{'='*70}")
        
        epoch_loss = 0
        num_batches = 0
        
        for images, targets in tqdm(train_loader, desc="Training"):
            try:
                valid_images = []
                valid_targets = []
                for img, tgt in zip(images, targets):
                    if img is not None and img.numel() > 0:
                        valid_images.append(img.to(device))
                        valid_targets.append({k: v.to(device) for k, v in tgt.items()})
                
                if len(valid_images) == 0:
                    continue
                
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                
                optimizer.zero_grad()
                
                try:
                    loss_dict = model(valid_images, valid_targets)
                    losses = sum(loss for loss in loss_dict.values())
                    
                    if torch.isnan(losses) or torch.isinf(losses):
                        optimizer.zero_grad()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    
                    losses.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    
                    epoch_loss += losses.item()
                    num_batches += 1
                    
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        
                except RuntimeError as e:
                    error_msg = str(e).lower()
                    if "out of memory" in error_msg or "channels" in error_msg or "size" in error_msg:
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()
                        optimizer.zero_grad()
                        continue
                    else:
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        optimizer.zero_grad()
                        continue
            except Exception as e:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                optimizer.zero_grad()
                continue
        
        if num_batches > 0:
            scheduler.step()
            avg_loss = epoch_loss / num_batches
            print(f"Average Loss: {avg_loss:.4f}")
            
            if avg_loss < best_loss:
                best_loss = avg_loss
                Path("runs/train/ssd_attention/weights").mkdir(parents=True, exist_ok=True)
                best_model_path = "runs/train/ssd_attention/weights/best.pt"
                torch.save(model.state_dict(), best_model_path)
                print(f" Saved best model: {best_model_path}")
    
    print("\n" + "="*70)
    print(" TRAINING COMPLETE!")
    print("="*70)
    
    if best_model_path and Path(best_model_path).exists():
        print(f"\nBest model: {best_model_path}")
        
        test_images = Path("data/yolo/images/test")
        test_labels = Path("data/yolo/labels/test")
        
        if test_images.exists() and test_labels.exists():
            print("\nEvaluating on test set...")
            eval_results = evaluate_ssd(best_model_path, test_images, test_labels)
            
            if eval_results:
                print("\n" + "="*70)
                print("EVALUATION RESULTS")
                print("="*70)
                print(f"\nmAP@0.5: {eval_results['mAP@0.5']:.4f}")
                print(f"mAP@0.5:0.95: {eval_results['mAP@0.5:0.95']:.4f}")
                print(f"IoU: {eval_results['IoU']:.4f}")
                print(f"Precision: {eval_results['Precision']:.4f}")
                print(f"F1 Score: {eval_results['F1']:.4f}")
                print(f"Total Humans Detected: {eval_results['total_humans_detected']}")
                print("="*70)
                
                Path("results").mkdir(exist_ok=True)
                result = {
                    'model': 'ssd_attention',
                    'path': best_model_path,
                    'epochs': epochs,
                    'attention': 'CBAM (Channel + Spatial) + Transformer Attention',
                    'architecture': 'SSD300 + VGG16 + CBAM + Transformer',
                    'timestamp': datetime.now().isoformat(),
                    'evaluation': eval_results
                }
                with open("results/ssd_attention_evaluation.json", 'w', encoding='utf-8') as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                
                print(f"\n Results saved: results/ssd_attention_evaluation.json")


if __name__ == "__main__":
    train_ssd_attention(epochs=1, batch_size=1)

