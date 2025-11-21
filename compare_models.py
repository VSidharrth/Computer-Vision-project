
import sys
import io
import os
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Fix encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

from evaluate_models import evaluate_yolo, evaluate_pytorch_model

def create_comparison_charts(results_df, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Group by model type
    pretrained = results_df[results_df['type'] == 'pretrained']
    trained = results_df[results_df['type'] == 'trained']
    
    # Comparison chart
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    metrics = ['mAP@0.5', 'mAP@0.5:0.95', 'IoU', 'Precision', 'Recall', 'F1']
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx // 3, idx % 3]
        
        models = []
        pretrained_vals = []
        trained_vals = []
        
        for model_name in ['YOLOv8s', 'Faster R-CNN', 'SSD']:
            pretrained_row = pretrained[pretrained['model'].str.contains(model_name.split()[0], case=False, na=False)]
            trained_row = trained[trained['model'].str.contains(model_name.split()[0], case=False, na=False)]
            
            if not pretrained_row.empty:
                models.append(model_name)
                pretrained_vals.append(pretrained_row[metric].values[0])
            else:
                pretrained_vals.append(0)
            
            if not trained_row.empty:
                if model_name not in models:
                    models.append(model_name)
                trained_vals.append(trained_row[metric].values[0])
            else:
                trained_vals.append(0)
        
        x = range(len(models))
        width = 0.35
        
        ax.bar([i - width/2 for i in x], pretrained_vals, width, label='Pretrained', alpha=0.8)
        ax.bar([i + width/2 for i in x], trained_vals, width, label='Trained', alpha=0.8)
        
        ax.set_xlabel('Model')
        ax.set_ylabel(metric)
        ax.set_title(f'{metric} Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'model_comparison.png', dpi=300, bbox_inches='tight')
    print(f" Saved: {output_dir / 'model_comparison.png'}")
    plt.close()

def main():
    print("="*70)
    print("MODEL COMPARISON: PRETRAINED vs TRAINED")
    print("="*70)
    
    test_images = Path("data/yolo/images/test")
    test_labels = Path("data/yolo/labels/test")
    
    if not test_images.exists():
        print(f" Test dataset not found: {test_images}")
        return
    
    results = []
    
    # Evaluate pretrained models (test directly without training)
    print("\n" + "="*70)
    print("1. EVALUATING PRETRAINED MODELS (Direct Test - No Training)")
    print("="*70)
    print("Note: These models are tested directly on test dataset")
    print("without any training. They detect only humans.\n")
    
    # YOLOv8s pretrained
    if Path("yolov8s.pt").exists():
        print("\nTesting YOLOv8s (Pretrained - No Training)...")
        metrics = evaluate_yolo("yolov8s.pt", test_images, test_labels)
        if metrics:
            metrics['model'] = 'YOLOv8s'
            metrics['type'] = 'pretrained_no_training'
            results.append(metrics)
    
    # Evaluate trained models
    print("\n" + "="*70)
    print("2. EVALUATING TRAINED MODELS")
    print("="*70)
    
    # YOLOv8s trained
    yolov8s_path = Path("runs/train/yolov8s_attention/weights/best.pt")
    if yolov8s_path.exists():
        print("\nTesting YOLOv8s (Trained)...")
        metrics = evaluate_yolo(str(yolov8s_path), test_images, test_labels)
        if metrics:
            metrics['model'] = 'YOLOv8s'
            metrics['type'] = 'trained'
            results.append(metrics)
    
    # Faster R-CNN trained
    frcnn_path = Path("runs/train/faster_rcnn_attention/weights/best.pt")
    if frcnn_path.exists():
        print("\nTesting Faster R-CNN (Trained)...")
        metrics = evaluate_pytorch_model(str(frcnn_path), test_images, test_labels, 'faster_rcnn')
        if metrics:
            metrics['model'] = 'Faster R-CNN'
            metrics['type'] = 'trained'
            results.append(metrics)
    
    # SSD trained
    ssd_path = Path("runs/train/ssd_attention/weights/best.pt")
    if ssd_path.exists():
        print("\nTesting SSD (Trained)...")
        metrics = evaluate_pytorch_model(str(ssd_path), test_images, test_labels, 'ssd')
        if metrics:
            metrics['model'] = 'SSD'
            metrics['type'] = 'trained'
            results.append(metrics)
    
    if not results:
        print(" No models found for comparison!")
        return
    
    # Create DataFrame
    df = pd.DataFrame(results)
    Path("results").mkdir(exist_ok=True)
    
    # Save results
    df.to_csv("results/comparison_results.csv", index=False)
    
    with open("results/comparison_results.json", 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'results': results
        }, f, indent=2, ensure_ascii=False)
    
    # Print comparison
    print("\n" + "="*70)
    print("COMPARISON RESULTS")
    print("="*70)
    print("\n" + df.to_string(index=False))
    
    # Create charts
    print("\n" + "="*70)
    print("GENERATING COMPARISON CHARTS")
    print("="*70)
    create_comparison_charts(df, Path("results"))
    
    print("\n Comparison complete!")
    print("   - results/comparison_results.csv")
    print("   - results/comparison_results.json")
    print("   - results/model_comparison.png")

if __name__ == "__main__":
    main()

