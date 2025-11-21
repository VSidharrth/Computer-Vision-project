"""
Proper Super-Resolution Dataset Creation
Uses Real-ESRGAN or OpenCV for actual upscaling
"""
import sys
import io
import os
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
import shutil

# Fix encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

try:
    from realesrgan import RealESRGANer
    from realesrgan.archs.srvgg_arch import SRVGGNetCompact
    REALESRGAN_AVAILABLE = True
except ImportError:
    REALESRGAN_AVAILABLE = False
    print("⚠️  Real-ESRGAN not available. Using OpenCV upscaling.")


def upscale_image_opencv(image, scale=2):
    """Upscale using OpenCV (bicubic interpolation)."""
    h, w = image.shape[:2]
    new_h, new_w = int(h * scale), int(w * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def upscale_image_realesrgan(image, model, scale=2):
    """Upscale using Real-ESRGAN."""
    try:
        output, _ = model.enhance(image, outscale=scale)
        return output
    except Exception as e:
        print(f"⚠️  Real-ESRGAN error: {e}, using OpenCV fallback")
        return upscale_image_opencv(image, scale)


def process_image_sr(input_path, output_path, model=None, scale=2):
    """Process a single image with super-resolution."""
    # Read image
    img = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"⚠️  Could not read: {input_path}")
        return False
    
    # Upscale
    if model is not None and REALESRGAN_AVAILABLE:
        upscaled = upscale_image_realesrgan(img, model, scale)
    else:
        upscaled = upscale_image_opencv(img, scale)
    
    # Save
    cv2.imwrite(str(output_path), upscaled)
    return True


def create_sr_dataset(source_dir, output_dir, scale=2, use_realesrgan=False):
    """
    Create super-resolution dataset by actually upscaling images.
    
    Args:
        source_dir: Source dataset directory (YOLO format)
        output_dir: Output directory for SR dataset
        scale: Upscaling factor (2x, 4x)
        use_realesrgan: Whether to use Real-ESRGAN (if available)
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    
    print("="*70)
    print("CREATING SUPER-RESOLUTION DATASET")
    print("="*70)
    
    # Create output structure
    for split in ['train', 'val', 'test']:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    
    # Initialize Real-ESRGAN if requested
    model = None
    if use_realesrgan and REALESRGAN_AVAILABLE:
        try:
            # Try to load Real-ESRGAN model
            model_path = None  # Will auto-download if needed
            model = RealESRGANer(
                scale=4 if scale >= 4 else 2,
                model_path=model_path,
                model=SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4 if scale >= 4 else 2, act_type='prelu'),
                tile=0,
                tile_pad=10,
                pre_pad=0,
                half=False
            )
            print("✅ Real-ESRGAN model loaded")
        except Exception as e:
            print(f"⚠️  Could not load Real-ESRGAN: {e}")
            print("   Using OpenCV upscaling instead")
            model = None
    else:
        print("📝 Using OpenCV bicubic upscaling")
    
    # Process each split
    for split in ['train', 'val', 'test']:
        print(f"\n{'='*70}")
        print(f"Processing {split.upper()} split...")
        print(f"{'='*70}")
        
        source_images = source_dir / "images" / split
        source_labels = source_dir / "labels" / split
        output_images = output_dir / "images" / split
        output_labels = output_dir / "labels" / split
        
        if not source_images.exists():
            print(f"⚠️  {split} images not found, skipping")
            continue
        
        # Get all image files
        image_files = list(source_images.glob("*.jpg")) + list(source_images.glob("*.png"))
        print(f"Found {len(image_files)} images")
        
        # Process images
        success_count = 0
        for img_path in tqdm(image_files, desc=f"  Upscaling {split}"):
            output_img_path = output_images / img_path.name
            
            # Upscale image
            if process_image_sr(img_path, output_img_path, model, scale):
                success_count += 1
                
                # Copy label (coordinates stay normalized, so same file)
                label_path = source_labels / (img_path.stem + ".txt")
                output_label_path = output_labels / (img_path.stem + ".txt")
                
                if label_path.exists():
                    shutil.copy2(label_path, output_label_path)
        
        print(f"✅ Processed {success_count}/{len(image_files)} images")
    
    # Create dataset.yaml
    dataset_yaml = output_dir / "dataset.yaml"
    with open(dataset_yaml, 'w', encoding='utf-8') as f:
        f.write(f"""path: {output_dir.absolute()}
train: images/train
val: images/val
test: images/test

names:
  0: human
nc: 1
""")
    
    print("\n" + "="*70)
    print("✅ SUPER-RESOLUTION DATASET CREATED")
    print("="*70)
    print(f"\nOutput directory: {output_dir}")
    print(f"Dataset YAML: {dataset_yaml}")
    print(f"\n✅ All images upscaled by {scale}x")


if __name__ == "__main__":
    # Example usage
    source = Path("../../data/yolo")  # Adjust path as needed
    output = Path("../../data/sr")
    create_sr_dataset(source, output, scale=2, use_realesrgan=False)

