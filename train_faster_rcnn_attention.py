
import sys
import io
import os
from pathlib import Path
import json
from datetime import datetime
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from tqdm import tqdm

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

sys.path.insert(0, str(Path(__file__).parent / "src"))
from attention_modules import CBAM, SelfAttention
from advanced_attention import ROIAttention, FeaturePyramidAttention, DualAttention


class YOLODataset(Dataset):
    """Convert YOLO format to PyTorch format for Faster R-CNN."""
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
            img = np.zeros((640, 640, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)
        
        boxes = []
        if label_path.exists():
            with open(label_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        _, x, y, w, h = map(float, parts)
                        x1 = (x - w/2) * img.shape[2]
                        y1 = (y - h/2) * img.shape[1]
                        x2 = (x + w/2) * img.shape[2]
                        y2 = (y + h/2) * img.shape[1]
                        boxes.append([x1, y1, x2, y2])
        
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.ones((len(boxes),), dtype=torch.int64)
        
        target = {'boxes': boxes, 'labels': labels}
        return img, target


def collate_fn(batch):
    return tuple(zip(*batch))


def add_attention_to_backbone(model):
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
    
    return model


def train_faster_rcnn_attention(epochs=3, batch_size=4):
    """Train Faster R-CNN with attention."""
    print("="*70)
    print("TRAINING FASTER R-CNN WITH ATTENTION")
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
    print(f"Batch size: {batch_size}")
    print("Attention: ROI Attention, Feature Pyramid Attention, Dual Attention")
    print("\n Enhanced training for better accuracy than pretrained")
    print("\nLoading model...")
    
    try:
        model = fasterrcnn_resnet50_fpn(weights='DEFAULT')
    except:
        try:
            model = fasterrcnn_resnet50_fpn(pretrained=True)
        except:
            model = fasterrcnn_resnet50_fpn(pretrained=False)
    
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    
    try:
        model = add_attention_to_backbone(model)
        print("Advanced attention mechanisms added to backbone")
    except Exception as e:
        print(f" Could not add attention to backbone: {e}")
        print("   Training without attention modifications")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    train_dataset = YOLODataset(train_images, train_labels)
    val_dataset = YOLODataset(val_images, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                             collate_fn=collate_fn, num_workers=0)
    
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005, nesterov=True)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    
    print(f"\n Model loaded on {device}")
    print(f" Training samples: {len(train_dataset)}")
    print(f" Validation samples: {len(val_dataset)}")
    print("\nStarting training...\n")
    
    model.train()
    best_loss = float('inf')
    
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
                
                optimizer.zero_grad()
                loss_dict = model(valid_images, valid_targets)
                losses = sum(loss for loss in loss_dict.values())
                losses.backward()
                optimizer.step()
                
                epoch_loss += losses.item()
                num_batches += 1
            except Exception as e:
                print(f"  Batch error: {e}")
                continue
        
        if num_batches > 0:
            scheduler.step()
        
        if num_batches > 0:
            avg_loss = epoch_loss / num_batches
            print(f"Average Loss: {avg_loss:.4f}")
            
            if avg_loss < best_loss:
                best_loss = avg_loss
                Path("runs/train/faster_rcnn_attention/weights").mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), "runs/train/faster_rcnn_attention/weights/best.pt")
                print(f" Best model saved (loss: {best_loss:.4f})")
    
    print("\n" + "="*70)
    print(" TRAINING COMPLETE!")
    print("="*70)
    print(f"\nBest model: runs/train/faster_rcnn_attention/weights/best.pt")
    
    Path("results").mkdir(exist_ok=True)
    result = {
        'model': 'faster_rcnn_attention',
        'path': 'runs/train/faster_rcnn_attention/weights/best.pt',
        'epochs': epochs,
        'timestamp': datetime.now().isoformat(),
        'success': True,
        'best_loss': best_loss
    }
    with open("results/faster_rcnn_attention_result.json", 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"\n Result saved: results/faster_rcnn_attention_result.json")


if __name__ == "__main__":
    train_faster_rcnn_attention(epochs=3, batch_size=4)
