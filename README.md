# Embodied Adversarial Reasoning Theory (EART)

## Overview

This repository contains the implementation of **"Thinking Like the Adversary: A Theory of Cognitive Identity Transformation in Embodied AI"**.

The Embodied Adversarial Reasoning Theory (EART) is a novel theoretical framework enabling embodied AI systems to adopt the cognitive perspective of adversarial entities. EART provides a mathematical formulation for cognitive perspective inversion, transforming the reasoning process from "how to find something" to "how to hide something." The theory integrates principles from cognitive psychology and game theory, establishing foundations for adversarial reasoning in embodied systems.

## Theoretical Foundation

EART emerged from observations that experts in criminal investigation and forensic analysis consistently employ cognitive transformation—adopting the adversarial agent's perspective—to overcome detection limitations. The central proposition states:

> An embodied AI system achieves superior performance in adversarial contexts through strategic metacognitive perspective switching, temporarily transforming its self-model to match an adversarial agent's perspective while maintaining awareness of this process.

### Mathematical Formulation

We formalize adversarial scenarios as a two-player non-cooperative game. Let $\mathcal{E}$ be the environmental state space, $\mathcal{A}_p$ and $\mathcal{A}_a$ denote the primary and adversary agent's action spaces. The adversarial reasoning problem is defined as:

$$\max_{a_p \in \mathcal{A}_p} \min_{a_a \in \mathcal{A}_a} P_s(a_p, a_a, e)$$

where $e \in \mathcal{E}$ is the environmental state. EART enables strategic self-model transformation through:

$$M_{\text{active}}(t) = \alpha(t) \cdot M_p + (1-\alpha(t)) \cdot \mathcal{T}(M_p \rightarrow M_a)$$

where $\mathcal{T}$ is the perspective transformation function.

## Framework Architecture

The EART framework comprises four integrated modules:

### 1. Metacognitive Identity Control Module (MICM)

Maintains task awareness while simulating different roles, ensuring goal consistency during identity transitions.

- **Components**: Metacognitive layer (multi-head self-attention), identity conflict detector (cross-attention), task preservation layer (ResNet-style residual connections)
- **Function**: Regulates the detection process through uncertainty estimation and adaptive confidence thresholding

### 2. Environmental Suitability Assessment Module (ESAM)

Evaluates environmental characteristics to determine regions suitable for target concealment.

- **Components**: Environmental feature extractor (depthwise separable convolutions), terrain analyzer, concealment evaluator (multi-scale feature fusion), accessibility evaluator (attention gating)
- **Function**: Implements "ecological validity" mechanism by establishing correlations between environmental features and target presence probability

### 3. Perspective Inversion Module (PIM)

Enables the system to transform from a detector perspective to a concealer perspective.

- **Components**: Identity coherence module (transformer encoders), coherence gating (FC layers with sigmoid), identity transformation layer (MLPs)
- **Function**: Implements cognitive transformation between detector and concealer perspectives via FiLM modulation

### 4. Strategic Motivation Modeling Module (SMMM)

Models the decision-making processes of potential adversaries.

- **Components**: Environmental encoder (CNN-based), attention mechanism (transformer-based), strategy predictor (multi-layer perceptron)
- **Function**: Generates concealment hypotheses through counterfactual analysis

## Experimental Results

We validate EART through UAV-based detection of concealed opium poppy cultivation. Results over 5 independent runs demonstrate significant performance improvements:

| Model | mAP@0.5 (%) | Precision (%) | Recall (%) | F1-Score (%) |
|-------|-------------|---------------|------------|--------------|
| YOLOv7 | 53.3±1.2 | 57.7±1.5 | 49.2±1.8 | 53.1±1.4 |
| FasterRCNN | 0.59±0.15 | 1.46±0.32 | 0.83±0.21 | 1.06±0.24 |
| RTDETR | 65.6±1.4 | 14.6±1.2 | 66.9±1.6 | 23.9±1.3 |
| NanoDet | 91.1±0.5 | 87.8±0.6 | 87.5±0.7 | 87.6±0.5 |
| Embodied | 40.6±1.8 | 75.3±1.4 | 47.4±2.1 | 58.2±1.6 |
| Embodied-IIET | 64.1±1.1 | 91.4±0.7 | 69.7±1.3 | 79.1±0.9 |
| **Embodied-EART** | **92.5±0.4** | **94.0±0.3** | **95.2±0.4** | **93.4±0.3** |

### Ablation Study

| Model | mAP@0.5 | Precision | Recall | F1-Score |
|-------|---------|-----------|--------|----------|
| Embodied-IIET | 64.1±1.1 | 91.4±0.7 | 69.7±1.3 | 79.1±0.9 |
| w/o MICM | 65.9±1.0 | 93.3±0.5 | 71.4±1.2 | 80.9±0.8 |
| w/o ESAM | 68.8±0.9 | 96.1±0.4 | 73.5±1.1 | 83.3±0.7 |
| w/o APSM | 70.3±1.3 | 66.8±1.8 | 74.9±1.4 | 74.2±1.5 |
| **Embodied-EART** | **92.5±0.4** | **94.0±0.3** | **95.2±0.4** | **93.4±0.3** |

## Installation

```bash
# Clone the repository
git clone https://github.com/xiaoyanLi629/EART.git
cd EART

# Create conda environment
conda env create -f environment.yml
conda activate eart

# Or install dependencies manually
pip install torch torchvision
pip install numpy pandas matplotlib
pip install opencv-python pillow
```

## Usage

### Training

```bash
# Train the Embodied-EART model
python train.py --model embodied_eart --epochs 2000 --batch_size 128

# Train with specific configuration
python train.py --model embodied_eart --backbone efficientnet_b4 --lr 1e-4
```

### Evaluation

```bash
# Evaluate on validation set
python validate.py --model embodied_eart --checkpoint path/to/checkpoint.pth

# Generate heatmap visualizations
python heatmaps.py --model embodied_eart --checkpoint path/to/checkpoint.pth
```

### Prediction

```bash
# Run inference on new images
python predict.py --model embodied_eart --checkpoint path/to/checkpoint.pth --input path/to/images
```

## Project Structure

```
EART/
├── models/                    # Model architectures
│   ├── basic.py              # Baseline model
│   ├── embodied.py           # Embodied baseline
│   ├── embodied_eart.py      # Full EART implementation
│   ├── embodied_iiet.py      # IIET variant
│   └── ...                   # Other baseline models
├── train.py                  # Training script
├── validate.py               # Validation script
├── predict.py                # Inference script
├── dataset.py                # Dataset loading
├── loss.py                   # Loss functions
├── heatmaps.py               # Visualization
├── environment.yml           # Conda environment
└── README.md
```

## Training Procedure

We employ a progressive training strategy:

1. **Base Detector Pretraining**: Backbone and FPN pretrained for 2000 epochs
2. **Module-wise Training**: Sequential introduction of EART modules (PIM: 1000 epochs, SMMM: 1000 epochs)
3. **End-to-end Fine-tuning**: Joint fine-tuning for 2000 epochs

Training hyperparameters:

- Optimizer: Adam (lr=1e-4, weight decay=1e-4)
- Learning rate schedule: Cosine annealing
- Batch size: 128
- Data augmentation: Random flips, rotation (±15°), scaling (0.8-1.2), mosaic, mixup

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{eart2026,
  title={Thinking Like the Adversary: A Theory of Cognitive Identity Transformation in Embodied AI},
  author={Anonymous},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2026}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
