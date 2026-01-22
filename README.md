# EART: Embodied Adversarial Reasoning Theory

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official implementation of **"Thinking Like the Adversary: A Theory of Cognitive Identity Transformation in Embodied AI"**

## Overview

This repository contains the implementation of the **Embodied Adversarial Reasoning Theory (EART)**, a novel theoretical framework that enables embodied AI systems to adopt the cognitive perspective of adversarial entities. EART fundamentally transforms detection paradigms by reasoning from the adversarial agent's viewpoint rather than merely searching from a primary agent's perspective.

### Key Features

- **Metacognitive Identity Control Module (MICM)**: Maintains operational coherence during identity transitions
- **Environmental Suitability Assessment Module (ESAM)**: Evaluates environmental characteristics for concealment potential
- **Perspective Inversion Module (PIM)**: Enables cognitive transformation from detector to concealer perspective
- **Strategic Motivation Modeling Module (SMMM)**: Models adversarial decision-making processes
- **Adaptive Perspective Switching Module (APSM)**: Dynamically balances primary and adversarial perspectives

## Architecture

```
Input Image → Feature Extraction (EfficientNet-B4 + FPN)
                    ↓
    ┌───────────────┼───────────────┐
    ↓               ↓               ↓
  MICM            ESAM            PIM
    │               │               │
    └───────────────┼───────────────┘
                    ↓
                  SMMM
                    ↓
                  APSM
                    ↓
              Final Detection
```

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.9+
- CUDA 11.0+ (for GPU training)
- 8GB+ GPU memory

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/EART.git
cd EART

# Create conda environment
conda env create -f environment.yml
conda activate poppy

# Or install dependencies manually
pip install torch==1.9.0 torchvision==0.10.0
pip install timm==0.4.12 albumentations==1.1.0 opencv-python
pip install matplotlib pandas tqdm tensorboard torchinfo
pip install pycocotools torchmetrics seaborn scikit-learn
```

## Project Structure

```
EART/
├── models/                    # Model architectures
│   ├── basic.py              # Baseline detector
│   ├── embodied.py           # Embodied intelligence model
│   ├── embodied_adv.py       # Advanced embodied model
│   ├── embodied_iiet.py      # IIET model
│   ├── embodied_eart.py      # Full EART model
│   ├── fasterrcnn.py         # Faster R-CNN baseline
│   ├── nanodet.py            # NanoDet baseline
│   ├── rtdetr.py             # RT-DETR baseline
│   └── yolov7.py             # YOLOv7 baseline
├── train.py                   # Training script
├── validate.py                # Validation script
├── predict.py                 # Inference script
├── dataset.py                 # Dataset loading utilities
├── loss.py                    # Loss functions
├── utils.py                   # Utility functions
├── model.py                   # Model factory
├── model_config.py            # Model configurations
├── heatmaps.py                # Heatmap visualization
├── environment.yml            # Conda environment
└── README.md                  # This file
```

## Usage

### Training

```bash
# Train baseline model
python train.py --model_type basic --epochs 2000 --batch_size 128

# Train EART model (full configuration)
python train.py --model_type embodied_eart \
    --epochs 2000 \
    --batch_size 128 \
    --use_memory \
    --use_active_perception \
    --use_mcg \
    --use_esa \
    --coherence_factor 0.5
```

### Ablation Studies

```bash
# Without MICM
python train.py --model_type embodied_eart --ablation_mode no_mcg

# Without ESAM
python train.py --model_type embodied_eart --ablation_mode no_esa

# Without APSM
python train.py --model_type embodied_eart --ablation_mode no_apsm

# Baseline (IIET without EART modules)
python train.py --model_type embodied_iiet
```

### Inference

```bash
python predict.py \
    --model_path outputs/best_model.pth \
    --image_path path/to/image.jpg \
    --model_type embodied_eart \
    --conf_threshold 0.25
```

### Validation

```bash
python validate.py \
    --model_path outputs/best_model.pth \
    --data_dir path/to/data \
    --model_type embodied_eart \
    --generate_heatmap
```

## Model Configurations

| Model | Description | Key Components |
|-------|-------------|----------------|
| `basic` | Baseline ViT-CNN detector | Feature extraction only |
| `embodied` | Embodied intelligence model | Memory, active perception |
| `embodied_adv` | Advanced embodied model | Hard sample mining |
| `embodied_iiet` | IIET model | PIM, SMMM |
| `embodied_eart` | Full EART model | MICM, ESAM, PIM, SMMM, APSM |

## Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model_type` | basic | Model architecture |
| `--model_size` | tiny | Model size (tiny/small/base/large) |
| `--epochs` | 2000 | Number of training epochs |
| `--batch_size` | 128 | Batch size |
| `--lr` | 1e-4 | Learning rate |
| `--img_size` | 224 | Input image size |
| `--coherence_factor` | 0.5 | Identity coherence factor |
| `--use_mcg` | False | Enable MICM |
| `--use_esa` | False | Enable ESAM |

## Results

### Performance Comparison

| Model | mAP@0.5 (%) | Precision (%) | Recall (%) | F1-Score (%) |
|-------|-------------|---------------|------------|--------------|
| YOLOv7 | 53.3 | 57.7 | 49.2 | 53.1 |
| Faster R-CNN | 0.59 | 1.46 | 0.83 | 1.06 |
| RT-DETR | 65.6 | 14.6 | 66.9 | 23.9 |
| NanoDet | 91.1 | 87.8 | 87.5 | 87.6 |
| Embodied-Baseline | 40.6 | 75.3 | 47.4 | 58.2 |
| Embodied-IIET | 64.1 | 91.4 | 69.7 | 79.1 |
| **Embodied-EART** | **92.5** | **94.0** | **95.2** | **93.4** |

### Ablation Study

| Configuration | mAP@0.5 (%) | Precision (%) | Recall (%) | F1-Score (%) |
|---------------|-------------|---------------|------------|--------------|
| Embodied-IIET | 64.1 | 91.4 | 69.7 | 79.1 |
| EART w/o MICM | 65.9 | 93.3 | 71.4 | 80.9 |
| EART w/o ESAM | 68.8 | 96.1 | 73.5 | 83.3 |
| EART w/o APSM | 70.3 | 66.8 | 74.9 | 74.2 |
| **Full EART** | **92.5** | **94.0** | **95.2** | **93.4** |

## Heatmap Visualization

The model generates attention heatmaps revealing:
- **Anticipatory Detection**: Identifying concealed targets with minimal visual evidence
- **Contextual Reasoning**: Detection confidence influenced by environmental context
- **Strategic Pattern Recognition**: Focus on areas consistent with concealment strategies

## Citation

If you find this work useful, please cite:

```bibtex
@article{eart2026,
  title={Thinking Like the Adversary: A Theory of Cognitive Identity Transformation in Embodied AI},
  author={Li, Xiaoyan},
  journal={arXiv preprint},
  year={2026}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Vision Transformer implementation based on [timm](https://github.com/rwightman/pytorch-image-models)
- Data augmentation powered by [Albumentations](https://albumentations.ai/)
