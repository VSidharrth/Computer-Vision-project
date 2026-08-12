# Enhanced Human Detection in Drone-Based Search and Rescue Operations

A computer vision project for **human detection in aerial imagery** designed for UAV-assisted search-and-rescue (SAR) operations.

The project investigates how modern object detectors can be improved for the challenging conditions found in aerial surveillance, particularly **small, distant, partially occluded and low-resolution human targets**. It compares lightweight real-time detectors with more computationally intensive architectures and explores **attention mechanisms, multi-scale feature enhancement, transformer attention and super-resolution preprocessing**.

## Project Overview

Search-and-rescue drones can survey areas that are difficult or dangerous for rescue teams to access. However, people captured from aerial viewpoints are often very small relative to the image, partially occluded, surrounded by clutter, or affected by lighting and environmental conditions.

This project evaluates multiple object-detection approaches and develops attention-enhanced variants to improve human localization.

The overall workflow is:

```text
                    SARD Dataset
                         │
                         ▼
              Data Preparation / Augmentation
                         │
              ┌──────────┴──────────┐
              │                     │
        Classical Detectors    Enhanced Detectors
              │                     │
       ┌──────┼──────┐       ┌──────┼───────────────┐
       ▼      ▼      ▼       ▼      ▼               ▼
    YOLOv8s   SSD  Faster   CBAM  Transformer    Super-
                    R-CNN   /P2   Attention      Resolution
                                      │             │
                                      ▼             ▼
                              Enhanced Detection
                                      │
                                      ▼
                            Model Evaluation
                                      │
                                      ▼
                              Flask Web App
                                      │
                                      ▼
                         UAV SAR Detection Interface
```

---

## Objectives

The project focuses on four major objectives:

1. Develop an effective human detector for UAV-based search-and-rescue imagery.
2. Compare different object-detection architectures under the same application setting.
3. Investigate attention and feature-enhancement techniques for small-object detection.
4. Build a real-time interface for model selection, visualization and inference.

---

## Dataset

The experiments use the **Search and Rescue Dataset (SARD)**.

The project report describes the dataset as containing:

| Split | Images |
|---|---:|
| Training | 4,041 |
| Validation | 1,144 |
| Testing | 570 |

The images represent challenging real-world aerial search-and-rescue conditions, including variation in:

- Human scale
- Lighting
- Terrain
- Background clutter
- Human pose
- Occlusion
- Viewing distance

The repository uses the **YOLO annotation format** for the detection experiments.

Expected dataset structure:

```text
data/
└── yolo/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

---

# Detection Models

The repository contains experiments with several detector families.

## 1. YOLOv8

YOLOv8 is used as the main real-time detection family.

The repository contains pretrained weights including:

```text
yolov8s.pt
yolo11n.pt
```

and experiments involving:

- YOLOv8s fine-tuning
- YOLOv8n with ResCBAM and P2 feature enhancement
- YOLOv8s with attention
- YOLOv8s with transformer attention

### YOLOv8s fine-tuning

The fine-tuned YOLOv8s model achieved the strongest overall performance reported in the project:

| Metric | Result |
|---|---:|
| mAP@0.5 | **0.9419** |
| mAP@0.5:0.95 | **0.6403** |
| Precision | **0.9622** |
| F1-score | **0.9280** |
| Average IoU | **0.8122** |
| Human detections | **736** |

This makes the fine-tuned YOLOv8s the strongest overall model reported in the project.

---

## 2. YOLOv8n + ResCBAM + P2

A lightweight YOLOv8n architecture is enhanced using:

- **ResCBAM attention**
- **P2 feature enhancement**

The goal is to improve feature representation for small aerial targets while retaining a lightweight detector suitable for real-time applications.

Reported performance:

| Metric | Result |
|---|---:|
| mAP@0.5 | **0.9153** |
| IoU | **0.8087** |
| F1-score | **0.8823** |
| Human detections | **746 / 800** |

The architecture is implemented through the repository's custom YOLO attention components.

---

# Attention Mechanisms

Attention is a major component of the project.

The repository includes:

```text
attention_modules.py
advanced_attention.py
transformer_attention.py
custom_yolo_attention.py
```

These modules explore different ways of making the detector emphasize informative visual features.

## CBAM

The repository implements **Convolutional Block Attention Module (CBAM)** components using:

- Channel attention
- Spatial attention

The intention is to suppress irrelevant background information while emphasizing regions containing human targets.

## Advanced Attention

The project also contains:

- ROI attention
- Feature Pyramid Attention
- Dual Attention
- Self-Attention

These mechanisms target different parts of the detection pipeline, including feature maps and multi-scale representations.

## Transformer Attention

`transformer_attention.py` implements a transformer-style self-attention block using PyTorch multi-head attention.

The module operates on CNN feature maps by transforming:

```text
B × C × H × W
```

into a sequence of spatial tokens:

```text
B × HW × C
```

and applying multi-head self-attention.

The project also explores a:

```text
YOLOv8s + Transformer Attention
```

configuration in the detection neck.

---

# SSD and Faster R-CNN

The project also evaluates two-stage and single-shot detectors beyond YOLO.

## Faster R-CNN

The repository includes:

```text
train_faster_rcnn_attention.py
testfrcnnattention.py
faster_rcnn_attention_result.json
faster_rcnn_attention_evaluation.json
```

The Faster R-CNN implementation incorporates attention modules into the backbone/FPN pipeline.

The repository uses:

- ResNet50-FPN
- Dual attention
- Feature Pyramid Attention
- ROI-oriented attention components

## SSD

The project includes an attention-enhanced SSD implementation:

```text
train_ssd_attention_fixed.py
ssd_attention_result.json
```

The attention-enhanced SSD head incorporates:

- CBAM
- Transformer-style attention

---

# Pretrained vs Trained Models

The repository explicitly includes evaluation of pretrained detectors **without additional training**.

The stored results are:

| Model | mAP@0.5 | IoU | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| YOLOv8s — pretrained | 0.2281 | 0.3916 | 0.8978 | 0.2281 | 0.3638 |
| Faster R-CNN — pretrained | 0.3607 | 0.3507 | 0.7857 | 0.3607 | 0.4944 |
| SSD — pretrained | 0.2650 | 0.3658 | 0.9238 | 0.2650 | 0.4119 |

This comparison demonstrates the importance of **fine-tuning the detectors on the SARD human-detection task** rather than relying directly on generic pretrained weights.

---

# Super-Resolution

Small human targets are one of the main challenges in aerial search-and-rescue imagery.

The repository includes:

```text
super_resolution.py
create_sr_dataset.py
```

for super-resolution preprocessing.

The implementation supports:

- **Real-ESRGAN**
- OpenCV bicubic upscaling as a fallback

The pipeline can upscale images before detection:

```text
Low-resolution aerial image
          │
          ▼
    Super-resolution
          │
          ▼
Enhanced image representation
          │
          ▼
      Object detector
```

The implementation supports configurable scaling, including 2× and 4× configurations.

The project also investigates the combination of **DETR + super-resolution** for fine-grained recognition.

The report notes that super-resolution improves fine-level recognition in some settings, although the YOLO-based models remain stronger in overall detection rate and recall.

---

# DETR

The repository includes:

```text
DETR_DIRECT_TESTING.ipynb
Detr_yolo__with_SResolution.ipynb
```

These notebooks investigate transformer-based object detection and its combination with super-resolution.

The purpose is to compare a transformer-oriented detection approach against the YOLO-based real-time detectors and study whether improved image resolution benefits small-target recognition.

---

# Training and Evaluation

The repository contains separate scripts/notebooks for training and evaluation.

Important files include:

```text
YOLO_FT_50_EPOCH.ipynb
yv8attention.py
train_faster_rcnn_attention.py
train_ssd_attention_fixed.py
test_pretrained_models.py
compare_models.py
comprehensive_eval.py
```

Evaluation considers:

- mAP@0.5
- mAP@0.5:0.95
- IoU
- Precision
- Recall
- F1-score
- Number of detected humans

The repository also contains stored JSON/CSV evaluation results for reproducibility and comparison.

---

# Model Comparison

The project compares the performance of different detector families and enhanced variants rather than evaluating only a single model.

The comparison considers:

```text
Pretrained
    │
    ├── YOLOv8s
    ├── Faster R-CNN
    └── SSD

Fine-tuned / Enhanced
    │
    ├── YOLOv8s
    ├── YOLOv8n + ResCBAM + P2
    ├── YOLOv8s + Attention
    ├── YOLOv8s + Transformer Attention
    ├── Faster R-CNN + Attention
    ├── SSD + Attention
    └── DETR + Super-Resolution
```

---

# Explainability

The repository also contains:

```text
explainability.py
```

for model-analysis/visualization functionality.

The broader project goal is not only to obtain accurate detections but also to provide visual and quantitative information that can help inspect model behavior.

---

# Flask Deployment

The project includes a Flask-based deployment interface through:

```text
app.py
```

The interface supports:

- Model selection
- Image upload/input
- Human detection
- Bounding-box visualization
- Inference analysis
- Operational-style UAV SAR simulation

The deployment architecture is intended to demonstrate how the trained detector could be exposed through an interactive interface for search-and-rescue workflows.

---

# System Workflow

The complete system can be summarized as:

```text
                     Aerial Image
                          │
                          ▼
                 Preprocessing
                          │
              ┌───────────┴───────────┐
              │                       │
          Standard                Super-Resolution
          Pipeline                   Pipeline
              │                       │
              └───────────┬───────────┘
                          ▼
                    Object Detector
                          │
        ┌─────────────────┼──────────────────┐
        │                 │                  │
      YOLO             SSD             Faster R-CNN
        │                 │                  │
        └─────────────────┼──────────────────┘
                          │
                   Attention / Feature
                     Enhancement
                          │
                          ▼
                 Human Detections
                          │
                          ▼
                  Flask Interface
                          │
                          ▼
               SAR Visualization
```

---

# Repository Structure

```text
Computer-Vision-project/
│
├── YOLO_FT_50_EPOCH.ipynb
├── DETR_DIRECT_TESTING.ipynb
├── Detr_yolo__with_SResolution.ipynb
│
├── app.py
│
├── yv8attention.py
├── custom_yolo_attention.py
├── transformer_attention.py
├── attention_modules.py
├── advanced_attention.py
├── register_transformer.py
│
├── train_faster_rcnn_attention.py
├── testfrcnnattention.py
├── train_ssd_attention_fixed.py
│
├── test_pretrained_models.py
├── compare_models.py
├── comprehensive_eval.py
│
├── super_resolution.py
├── create_sr_dataset.py
├── explainability.py
│
├── pretrained_test_results.csv
├── pretrained_test_results.json
├── faster_rcnn_attention_result.json
├── faster_rcnn_attention_evaluation.json
├── ssd_attention_result.json
├── yolov8s_attention_result.json
├── yolov8s_attention_evaluation.json
│
├── yolov8s_transformer_neck.yaml
├── yolo11n.pt
├── yolov8s.pt
│
├── requirements.txt
├── setup.py
├── install_dependencies.py
│
├── Team_5_Computer_Vision_Poster.png
└── Computer vision Report.docx
```

---

# File Guide

| File | Purpose |
|---|---|
| `YOLO_FT_50_EPOCH.ipynb` | YOLOv8s fine-tuning experiment |
| `yv8attention.py` | YOLOv8 attention-enhancement implementation |
| `custom_yolo_attention.py` | Custom YOLO attention components |
| `transformer_attention.py` | Transformer self-attention modules |
| `attention_modules.py` | Channel/spatial attention components |
| `advanced_attention.py` | Advanced attention mechanisms |
| `train_faster_rcnn_attention.py` | Attention-enhanced Faster R-CNN training |
| `train_ssd_attention_fixed.py` | Attention-enhanced SSD training |
| `DETR_DIRECT_TESTING.ipynb` | DETR evaluation |
| `Detr_yolo__with_SResolution.ipynb` | DETR/YOLO and super-resolution experiments |
| `super_resolution.py` | Super-resolution preprocessing |
| `create_sr_dataset.py` | Super-resolution dataset generation |
| `compare_models.py` | Model comparison |
| `comprehensive_eval.py` | Multi-metric evaluation |
| `test_pretrained_models.py` | Direct pretrained-model testing |
| `explainability.py` | Explainability/visualization functionality |
| `app.py` | Flask-based deployment interface |
| `requirements.txt` | Python dependencies |
| `setup.py` | Package/setup configuration |
| `yolov8s_transformer_neck.yaml` | Transformer-enhanced YOLO configuration |
| `*.json`, `*.csv` | Stored experimental results |

---

# Installation

Clone the repository:

```bash
git clone https://github.com/VSidharrth/Computer-Vision-project.git
cd Computer-Vision-project
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The project primarily uses:

- Python
- PyTorch
- TensorFlow
- Ultralytics YOLO
- OpenCV
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Flask
- tqdm

For the Real-ESRGAN pipeline, the relevant Real-ESRGAN dependencies are also required.

---

# Dataset Configuration

Place the SARD dataset in the expected YOLO directory structure:

```text
data/
└── yolo/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

Update the dataset paths in the relevant scripts/notebooks before execution.

---

# Running the Project

## YOLO fine-tuning

Open:

```text
YOLO_FT_50_EPOCH.ipynb
```

and execute the cells after configuring the dataset path.

## Attention-enhanced YOLO

Use:

```text
yv8attention.py
```

and the associated attention modules/configuration files.

## Faster R-CNN

Run:

```bash
python train_faster_rcnn_attention.py
```

## SSD

Run:

```bash
python train_ssd_attention_fixed.py
```

## Model evaluation

For pretrained-model evaluation:

```bash
python test_pretrained_models.py
```

For multi-model comparison:

```bash
python compare_models.py
```

For comprehensive evaluation:

```bash
python comprehensive_eval.py
```

## Super-resolution

The super-resolution preprocessing utilities are provided through:

```bash
python super_resolution.py
```

and:

```bash
python create_sr_dataset.py
```

## Flask application

Run:

```bash
python app.py
```

The exact host/port configuration is defined in the application.

---

# Key Results

The principal result of the project is the **fine-tuned YOLOv8s** model:

> **mAP@0.5 = 0.9419**

with:

- mAP@0.5:0.95 = **0.6403**
- Precision = **0.9622**
- F1-score = **0.9280**
- Average IoU = **0.8122**
- 736 human detections

The lightweight **YOLOv8n + ResCBAM + P2** model also achieved strong performance:

- mAP@0.5 = **0.9153**
- IoU = **0.8087**
- F1-score = **0.8823**
- 746/800 humans detected in the reported evaluation

These results support the project's focus on combining strong object detection with architectural feature enhancement for aerial human detection.

---

# Key Findings

### 1. Fine-tuning matters

Generic pretrained detectors performed substantially worse when directly evaluated on the SARD human-detection task.

### 2. YOLO provides a strong accuracy–efficiency trade-off

The fine-tuned YOLOv8 models provide strong detection performance while remaining appropriate for real-time-oriented applications.

### 3. Small-object detection benefits from feature enhancement

The ResCBAM/P2 approach targets the loss of fine spatial information that occurs when detecting small humans in aerial images.

### 4. Attention can improve feature focus

CBAM, self-attention, dual attention, feature-pyramid attention and transformer-based components are investigated as ways of emphasizing relevant human features and suppressing background clutter.

### 5. Super-resolution is useful but not universally superior

The project investigates ESRGAN/Real-ESRGAN-style preprocessing for low-resolution aerial imagery. The report observes improvements in fine-level recognition in some configurations, while YOLO-based models remain stronger in overall detection performance.

### 6. Accuracy alone is not sufficient

For search-and-rescue applications, a useful detector must balance:

```text
Accuracy
   +
Recall
   +
Localization
   +
Inference efficiency
   +
Operational usability
```

---
# Project Poster

The repository includes the project poster:

```text
Team_5_Computer_Vision_Poster.png
```

---

# Project Report

The complete academic report is included as:

```text
Computer vision Report.docx
```

It contains the project background, motivation, methodology, system design, implementation, experiments, results and conclusions.

---

# Technologies

### Deep Learning
- YOLOv8
- Faster R-CNN
- SSD
- DETR
- CNNs
- Transformer attention

### Attention & Feature Enhancement
- CBAM
- Channel Attention
- Spatial Attention
- Dual Attention
- Feature Pyramid Attention
- Self-Attention
- Multi-Head Self-Attention
- P2 feature enhancement

### Image Processing
- OpenCV
- Real-ESRGAN / ESRGAN-style super-resolution
- Image augmentation

### Deployment
- Flask
- Python

### Evaluation
- mAP@0.5
- mAP@0.5:0.95
- IoU
- Precision
- Recall
- F1-score

---

# Authors
**V. Sidharrth**  
**B. G. Rajath Siddarth**  
**Paruchuri Sai**
---

**Computer Vision Project — 2025**
