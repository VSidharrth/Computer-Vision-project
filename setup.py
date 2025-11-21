
import sys
import io
import os
from pathlib import Path
import shutil

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

def main():
    print("="*70)
    print("SETTING UP CLEAN PROJECT")
    print("="*70)
    
    parent_data = Path("../data/yolo")
    local_data = Path("data/yolo")
    
    if parent_data.exists() and not local_data.exists():
        print(f"\nFound dataset at: {parent_data}")
        print("Creating symbolic link...")
        try:
            if sys.platform == 'win32':
                import subprocess
                subprocess.run(['mklink', '/J', str(local_data), str(parent_data.absolute())], 
                             shell=True, check=True)
                print(" Created junction link")
            else:
                local_data.symlink_to(parent_data.absolute())
                print(" Created symbolic link")
        except Exception as e:
            print(f" Could not create link: {e}")
            print("Copying dataset instead...")
            shutil.copytree(parent_data, local_data)
            print(" Copied dataset")
    elif local_data.exists():
        print(f"\n Dataset already exists: {local_data}")
    else:
        print(f"\n  Dataset not found at: {parent_data}")
        print("Please ensure data/yolo exists with images and labels")
        return
    
    dirs = [
        "data/sr",
        "runs/train",
        "results"
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f" Created: {dir_path}")
    
    print("\n" + "="*70)
    print(" SETUP COMPLETE")
    print("="*70)
    print("\nNext steps:")
    print("1. Create SR dataset: python create_sr_dataset.py")
    print("2. Train models: python train_*.py")
    print("3. Evaluate: python evaluate_models.py")
    print("4. Launch app: python app.py")

if __name__ == "__main__":
    main()

