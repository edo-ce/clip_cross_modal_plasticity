# Cross-Modal Plasticity in CLIP

Research framework for studying cross-modal plasticity in CLIP models. Tests whether text modality can compensate for damaged vision processing.

## Installation

```bash
git clone <repository-url>
cd clip_cross_modal_plasticity
pip install -r requirements.txt
```

## Usage

### Classification Experiment

Set `data.dataset` to one of: `cifar10`, `cifar100`, `caltech101`.

```bash
# CIFAR-10
python experiments/crossmodal_plasticity_test.py data.dataset=cifar10

# CIFAR-100
python experiments/crossmodal_plasticity_test.py data.dataset=cifar100

# Caltech-101
python experiments/crossmodal_plasticity_test.py data.dataset=caltech101
```

### Visual Entailment Experiment

Uses the SNLI-VE dataset (Flickr30k + SNLI text). No dataset option; run with default config or override lesion percentages:

```bash
# Default config
python experiments/entailment_plasticity_test.py

# Custom lesion percentages (e.g. 25%, 50%, 75%)
python experiments/entailment_plasticity_test.py lesion.percentages="[0.25,0.5,0.75]"
```

## Configuration

Experiment settings are in `configs/`. Key parameters:

- `data.dataset`: Dataset to use (cifar10, cifar100, caltech101)
- `lesion.percentages`: List of lesion percentages to test
- `training.baseline_epochs`: Epochs for baseline training
- `training.recovery_epochs`: Epochs for recovery training
