
import sys
import io
import os
from pathlib import Path

# Fix encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

sys.path.insert(0, str(Path(__file__).parent / "src"))
from super_resolution import create_sr_dataset

def main():
    print("="*70)
    print("CREATING SUPER-RESOLUTION DATASET")
    print("="*70)
    
    source_dir = Path("../data/yolo") 
    output_dir = Path("data/sr")
    
    if not source_dir.exists():
        print(f" Source dataset not found: {source_dir}")
        print("Please ensure data/yolo exists with images and labels")
        return
    
    print(f"\nSource: {source_dir}")
    print(f"Output: {output_dir}")
    print(f"Scale: 2x")
    print(f"Method: OpenCV Bicubic (Real-ESRGAN optional)")
    
    create_sr_dataset(source_dir, output_dir, scale=2, use_realesrgan=False)
    
    print("\ Super-Resolution dataset created!")
    print(f"   Location: {output_dir}")

if __name__ == "__main__":
    main()

