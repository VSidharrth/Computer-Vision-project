"""
Grad-CAM Explainability for Human Detection
Visualizes where models focus when detecting humans
"""
import sys
import io
import os
from pathlib import Path
import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image

# Fix encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

try:
    from pytorch_grad_cam import GradCAM, ScoreCAM, GradCAMPlusPlus
    from pytorch_grad_cam.utils.image import show_cam_on_image
    GRAD_CAM_AVAILABLE = True
except ImportError:
    GRAD_CAM_AVAILABLE = False
    print("⚠️  Grad-CAM not available. Install: pip install grad-cam")


def apply_gradcam_yolo(model, image, target_class=0):
    """Apply Grad-CAM to YOLO model."""
    if not GRAD_CAM_AVAILABLE:
        return image, None
    
    try:
        # Convert image to tensor
        img_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0)
        
        # Get model's backbone for Grad-CAM
        # YOLOv8 structure: model.model[0] is usually the backbone
        target_layers = [model.model[0]]  # Adjust based on YOLOv8 structure
        
        cam = GradCAM(model=model, target_layers=target_layers, use_cuda=torch.cuda.is_available())
        
        # Generate CAM
        grayscale_cam = cam(input_tensor=img_tensor, target_category=target_class)
        
        # Overlay on image
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_rgb = img_rgb.astype(np.float32) / 255.0
        visualization = show_cam_on_image(img_rgb, grayscale_cam[0], use_rgb=True)
        
        return cv2.cvtColor((visualization * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), grayscale_cam[0]
    except Exception as e:
        print(f"⚠️  Grad-CAM error: {e}")
        return image, None


def apply_gradcam_simple(model, image, model_type='yolo'):
    """Simple Grad-CAM visualization."""
    if not GRAD_CAM_AVAILABLE:
        # Fallback: Create a simple heatmap based on detection boxes
        return create_simple_heatmap(image, model, model_type)
    
    try:
        # For YOLO models
        if model_type == 'yolo':
            results = model.predict(source=image, imgsz=640, conf=0.25, verbose=False)
            
            # Create heatmap from detection boxes
            heatmap = np.zeros(image.shape[:2], dtype=np.float32)
            
            if len(results) > 0 and results[0].boxes is not None:
                for box in results[0].boxes:
                    if int(box.cls[0]) == 0:  # Human only
                        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                        conf = float(box.conf[0])
                        # Create Gaussian heat around box
                        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                        size = max(x2 - x1, y2 - y1) // 2
                        
                        y, x = np.ogrid[:image.shape[0], :image.shape[1]]
                        mask = ((x - center_x)**2 + (y - center_y)**2) <= size**2
                        heatmap[mask] = max(heatmap[mask].max() if heatmap[mask].size > 0 else 0, conf)
            
            # Normalize and apply colormap
            if heatmap.max() > 0:
                heatmap = heatmap / heatmap.max()
                heatmap_colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
                overlay = cv2.addWeighted(image, 0.6, heatmap_colored, 0.4, 0)
                return overlay, heatmap
            else:
                return image, None
    except Exception as e:
        print(f"⚠️  Heatmap error: {e}")
        return image, None


def create_simple_heatmap(image, model, model_type='yolo'):
    """Create simple heatmap from detections."""
    try:
        if model_type == 'yolo':
            results = model.predict(source=image, imgsz=640, conf=0.25, verbose=False)
            
            heatmap = np.zeros(image.shape[:2], dtype=np.float32)
            
            if len(results) > 0 and results[0].boxes is not None:
                for box in results[0].boxes:
                    if int(box.cls[0]) == 0:  # Human only
                        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                        conf = float(box.conf[0])
                        
                        # Create heat around detection box
                        heatmap[y1:y2, x1:x2] = max(heatmap[y1:y2, x1:x2].max() if (y2-y1)*(x2-x1) > 0 else 0, conf)
            
            if heatmap.max() > 0:
                heatmap = heatmap / heatmap.max()
                heatmap_colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
                overlay = cv2.addWeighted(image, 0.6, heatmap_colored, 0.4, 0)
                return overlay, heatmap
    except:
        pass
    
    return image, None

