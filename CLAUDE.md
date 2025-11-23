# CLAUDE.md - Atomas Codebase Guide

This document provides guidance for AI assistants working with the Atomas codebase.

## Project Overview

**Atomas** is an ICLR 2025 research project implementing "Hierarchical Adaptive Alignment on Molecule-Text for Unified Molecule Understanding and Generation."

- **Purpose**: Hierarchical molecular representation learning framework that jointly learns representations from SMILES strings and text descriptions
- **Key Innovation**: Hierarchical Adaptive Alignment model that learns fine-grained fragment correspondence between two modalities at three semantic levels
- **Capabilities**: Supports molecule understanding (retrieval tasks) and generation (text-to-SMILES or SMILES-to-text)
- **Paper**: [OpenReview](https://openreview.net/forum?id=mun3bGqdDM)

## Directory Structure

```
Atomas/
├── main.py                    # Training entry point with argparse config
├── eval.py                    # Evaluation script
├── bulid_deepspeed_config.py  # DeepSpeed configuration builder
├── requirements.txt           # Python dependencies (196 packages)
│
├── _yamls/                    # Configuration files
│   ├── Pretrain_Atomas.yaml   # Pretraining config
│   └── Eval_Atomas.yaml       # Evaluation config
│
├── models/                    # Core model implementations
│   ├── atomas.py              # Main Atomas model (BaseModel + Atomas class)
│   └── cluster.py             # Hierarchical clustering & token management
│
├── dataset/                   # Data loading utilities
│   └── dataset.py             # Dataset classes for ChEBI-20 & PubChem
│
├── utils/                     # Utility modules
│   ├── loss_fct.py            # Loss functions (clip_loss, CrossEn, STM_CL)
│   ├── logger.py              # Custom logging handlers
│   ├── gather.py              # AllGather for distributed training
│   ├── retrieval_metrics.py   # Retrieval evaluation metrics
│   ├── mol_translation_metrics.py   # Molecule generation metrics
│   ├── fingerprint_metrics.py # Molecular fingerprint similarity
│   ├── text_translation_metrics.py  # Text generation metrics
│   └── fcd_metric.py          # Fréchet ChemNet Distance
│
└── figs/                      # Documentation figures
```

## Key Files

### Entry Points

| File | Purpose |
|------|---------|
| `main.py` | Training script with PyTorch Lightning, DDP, WandB logging |
| `eval.py` | Model evaluation with retrieval and generation metrics |

### Core Model Components

| File | Key Classes | Description |
|------|-------------|-------------|
| `models/atomas.py` | `BaseModel`, `Atomas` | Main model with MolT5 encoder, momentum encoders, contrastive learning |
| `models/cluster.py` | `CTM`, `TCBlock`, `TCAttention` | Token clustering with DPC-KNN, dynamic token management |

### Dataset Classes

| Class | Format | Columns/Keys |
|-------|--------|--------------|
| `ChEBI_20_data_Dataset` | TSV | cid, smiles, desc |
| `PubChem_Dataset` | Pickle | {smiles, text} |

## Build & Run Commands

### Installation
```bash
pip install -r requirements.txt
```

### Training
```bash
python main.py \
    --project Atomas \
    --data_dir ./data \
    --dataset ChEBI-20_data \
    --model_size base \
    --task genmol
```

### Evaluation
```bash
python eval.py --resume_from_checkpoint ./model_data/ckpt/checkpoint.ckpt
```

### DeepSpeed Config
```bash
python bulid_deepspeed_config.py --gradient_clipping 1.0 --optimizer Adam --lr 1e-4
```

## Code Architecture

### Model Architecture (Atomas)

1. **Encoders**: MolT5 encoder for both text and SMILES (pretrained from `data/pretrained/molt5decoder-{base|large}`)
2. **Momentum Encoders**: Momentum-updated copies for stable contrastive learning
3. **Hierarchical Alignment**: Three levels with CTM (Cluster Token Merge) modules
4. **Contrastive Learning**: Queue-based memory bank (default size: 13,200)

### Loss Functions

```python
loss = tsclosswt * loss_tsc + lmlosswt * loss_lm + wtilosswt * loss_wti
```

| Loss | Purpose | Default Weight |
|------|---------|----------------|
| `loss_tsc` | Text-SMILES Contrastive (momentum contrast with queue) | 1 |
| `loss_lm` | Language Modeling (T5 generation) | 10 |
| `loss_wti` | Within-Token Interaction (fragment-level alignment) | 1 |

### Training Pipeline

```
DataLoader → Atomas Model → Loss Computation → Backward → Optimizer Step
                ├─ Text encoding (MolT5)
                ├─ SMILES encoding (MolT5)
                ├─ Momentum encoder update
                └─ Hierarchical alignment (levels 0, 1, 2)
```

## Code Conventions

### Naming
- **Classes**: PascalCase (`Atomas`, `BaseModel`, `CTM`)
- **Functions**: snake_case (`training_step`, `get_text_smiles_feat`)
- **Private methods**: `_momentum_update`, `_dequeue_and_enqueue`
- **Variables**: snake_case with descriptive names (`loss_tsc`, `text_feats_moco`)

### Patterns
- All models inherit from `pl.LightningModule`
- Configuration via YAML + argparse override
- Distributed training with DDP strategy
- Momentum encoders updated with `@torch.no_grad()`

### Key Methods in `models/atomas.py`

| Method | Purpose |
|--------|---------|
| `forward()` | Main forward pass combining contrastive + generation + alignment |
| `align_level_0/1/2()` | Hierarchical alignment at different semantic levels |
| `wti()` | Within-Token Interaction for fragment-level matching |
| `get_text_smiles_feat()` | Feature extraction for retrieval tasks |
| `_momentum_update()` | Updates momentum encoders |
| `_dequeue_and_enqueue()` | Manages contrastive queue |

## Configuration

### Key Training Parameters (from `_yamls/Pretrain_Atomas.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `dataset` | "ChEBI-20_data" | Dataset name (or "pubchemstm") |
| `model_size` | "base" | Model size ("base" or "large") |
| `batch_size` | 2 | Training batch size |
| `max_epochs` | 100 | Maximum training epochs |
| `start_valid_epoch` | 95 | Start validation at this epoch |
| `queue_size` | 13200 | Contrastive queue size |
| `task` | "genmol" | Generation task ("genmol" or "gentext") |
| `precision` | "bf16" | Training precision |

## Expected Data Structure

```
data/
├── ChEBI-20_data/
│   ├── train.txt
│   ├── valid.txt
│   └── test.txt
├── pubchemstm/
│   └── distilled.pkl
└── pretrained/
    ├── molt5decoder-base/
    ├── molt5decoder-large/
    └── SciBERT/

model_data/
├── ckpt/          # Checkpoints
├── wandb/         # WandB logs
└── output_data/   # Predictions & metrics
```

## Dependencies

### Core Stack
- **PyTorch** 2.0.1 + **PyTorch Lightning** 1.7.0
- **Transformers** 4.34.0 (HuggingFace)
- **DeepSpeed** 0.11.0 (distributed training)
- **RDKit** 2023.3.3 (molecular operations)
- **WandB** 0.15.12 (experiment tracking)

## Metrics

### Retrieval Metrics (`utils/retrieval_metrics.py`)
- R@1, R@5, R@10, R@50, MeanR, MedianR, ROC-AUC, PR-AUC

### Generation Metrics
- **Molecule** (`utils/mol_translation_metrics.py`): BLEU, exact match, Levenshtein
- **Fingerprint** (`utils/fingerprint_metrics.py`): MACCS, RDK, Morgan similarity
- **Text** (`utils/text_translation_metrics.py`): BLEU-2/4, ROUGE-1/2/L

## Known Issues & Notes

1. **Filename typo**: `bulid_deepspeed_config.py` should be `build_deepspeed_config.py`
2. **Validation timing**: Metrics only logged after `start_valid_epoch` (default: 95)
3. **Hardcoded paths**: MolT5 model path constructed from `args.data_dir`
4. **SciBERT dependency**: Text metrics assume SciBERT at `data/pretrained/SciBERT`
5. **No pytest suite**: Testing is done through training/evaluation scripts

## Development Tips

1. **Adding new loss functions**: Add to `utils/loss_fct.py` and integrate in `models/atomas.py` forward pass
2. **New datasets**: Create class in `dataset/dataset.py` returning `{description, smiles}` dict
3. **Modifying architecture**: Key components are in `models/cluster.py` (token operations) and `models/atomas.py` (alignment)
4. **Debugging**: Use single GPU with `python main.py` (no distributed by default for debugging)

## Testing Changes

Since there's no pytest suite, test changes by:
1. Running training for a few steps with small batch size
2. Verifying loss values are reasonable
3. Running evaluation on validation split
4. Checking generated outputs in `output_data/`
