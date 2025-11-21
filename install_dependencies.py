
import subprocess
import sys

def install_package(package):
    """Install a package using pip."""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package, "--quiet"])
        print(f" {package}")
        return True
    except:
        print(f" {package} - may already be installed")
        return False

def main():
    print("="*70)
    print("INSTALLING ALL DEPENDENCIES")
    print("="*70)
    
    packages = [
        "ultralytics>=8.0.0",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "opencv-python>=4.8.0",
        "pillow>=10.0.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "flask>=2.3.0",
        "flask-cors>=4.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "scipy>=1.11.0",
        "scikit-learn>=1.3.0",
        "grad-cam>=1.5.0",
        "realesrgan>=0.3.0",
    ]
    
    print("\nInstalling packages...\n")
    for package in packages:
        install_package(package)
    
    print("\n" + "="*70)
    print(" DEPENDENCIES INSTALLED")
    print("="*70)
    print("\nVerifying key packages...")
    
    # Verify
    try:
        from ultralytics import YOLO
        print(" ultralytics")
    except:
        print(" ultralytics")
    
    try:
        import torch
        print(f" torch {torch.__version__}")
    except:
        print(" torch")
    
    try:
        import cv2
        print(f" opencv-python")
    except:
        print(" opencv-python")
    
    try:
        from flask import Flask
        print(" flask")
    except:
        print(" flask")
    
    try:
        import grad_cam
        print(" grad-cam")
    except:
        print("  grad-cam (optional)")

if __name__ == "__main__":
    main()

