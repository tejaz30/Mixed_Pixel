# Mixed-Pixel Detection in Agricultural Thermal Imagery

A research project investigating deep-learning architectures for unsupervised mixed-pixel detection in agricultural thermal imagery.

## 🎯 Project Status

**Current Phase:** Experiment 1 - KL vs VQ First-Stage Autoencoder Comparison

**Completed:**
- ✅ Preprocessing pipeline for datasets
- ✅ CAE baseline model and training scripts
- ✅ CAE models trained on four datasets
- ✅ KL and VQ autoencoder implementations
- ✅ Kaggle experiment notebook and sync infrastructure

**In Progress:**
- 🔄 Running KL vs VQ comparison on Kaggle

---

## 🚀 Quick Start

### For Kaggle Experiments

1. **Validate repository:**
   ```bash
   python scripts/validate_kaggle_ready.py
   ```

2. **Run experiment on Kaggle:**
   - Enable GPU T4 x2 for faster training (multi-GPU automatically enabled)
   - See [`scripts/KAGGLE_QUICKSTART.md`](scripts/KAGGLE_QUICKSTART.md)

3. **Sync results:**
   ```bash
   python scripts/sync_kaggle_results.py --notebook-url YOUR_USERNAME/notebook
   ```

### For Local Development

See [`AGENTS.md`](AGENTS.md) for development guidelines and agent instructions.

---

## 📁 Repository Structure

```
├── src/                    # Source code
│   ├── models/            # Model architectures
│   ├── training/          # Training scripts
│   ├── evaluation/        # Evaluation utilities
│   └── preprocessing/     # Dataset preprocessing
├── notebooks/             # Jupyter notebooks
│   └── kaggle_kl_vs_vq_experiment.ipynb
├── configs/               # Experiment configurations
│   └── experiment1/       # KL vs VQ configs
├── scripts/               # Utility scripts
│   ├── validate_kaggle_ready.py
│   ├── sync_kaggle_results.py
│   └── README.md
├── docs/                  # Project documentation
│   ├── CURRENT_STATE.md   # Current project status
│   ├── DECISIONS.md       # Research decisions log
│   └── ...
├── results/               # Experiment results
├── checkpoints/           # Model checkpoints (not in git)
└── outputs/               # Visualizations and outputs
```

---

## 📚 Documentation

### Project Governance
- **[AGENTS.md](AGENTS.md)** - Agent instructions and project governance
- **[docs/CURRENT_STATE.md](docs/CURRENT_STATE.md)** - Current project state
- **[docs/DECISIONS.md](docs/DECISIONS.md)** - Research decisions log
- **[docs/TRACKING_GUIDE.md](docs/TRACKING_GUIDE.md)** - Experiment tracking guide

### Scripts and Utilities
- **[scripts/README.md](scripts/README.md)** - Utility scripts overview
- **[scripts/KAGGLE_QUICKSTART.md](scripts/KAGGLE_QUICKSTART.md)** - Kaggle workflow guide

### Experiment Specifications
- **[.kiro/specs/](/.kiro/specs/)** - Detailed experiment specifications

### Research Records
- **[research/EXPERIMENT_REGISTRY.md](research/EXPERIMENT_REGISTRY.md)** - All experiments index
- **[research/RESEARCH_LOG.md](research/RESEARCH_LOG.md)** - Research diary
- **[research/LITERATURE_NOTES.md](research/LITERATURE_NOTES.md)** - Literature review

---

## 🔬 Experiments

### Experiment 1: KL vs VQ First-Stage Autoencoder
- **Status:** In Progress
- **Goal:** Compare KL-regularized and VQ-based autoencoders
- **Dataset:** No_Mixed
- **Documentation:** [.kiro/specs/02-kl-vs-vq/](.kiro/specs/02-kl-vs-vq/)

---

## 🛠️ Setup

### Requirements
- Python 3.8+
- PyTorch
- Weights & Biases (W&B) for experiment tracking
- See `requirements.txt` for full dependencies

### Installation
```bash
pip install -r requirements.txt

# Login to W&B (first time only)
wandb login
```

### Experiment Tracking

This project uses **Weights & Biases** for automated experiment tracking. Every training run automatically logs:
- Configuration and hyperparameters
- Training/validation metrics per epoch
- Git commit and branch
- Model architecture
- Best checkpoints

**Quick Start:**
```bash
# Training with tracking (default)
python scripts/train_kl.py --config configs/experiment1/kl_autoencoder.yaml

# View results at: https://wandb.ai/your-username/mixed-pixel-detection
```

**Offline Mode** (for environments without internet):
```python
tracker = ExperimentTracker(mode="offline")
# Sync later: wandb sync wandb/offline-run-*
```

**Documentation:**
- **[docs/TRACKING_GUIDE.md](docs/TRACKING_GUIDE.md)** - Complete tracking guide
- **[research/EXPERIMENT_REGISTRY.md](research/EXPERIMENT_REGISTRY.md)** - All experiments index

---

## 📊 Research Documentation

### Automated Tracking (W&B)
- Real-time metrics and visualizations
- Configuration management
- Run comparisons
- Artifact storage

### Human Research Records
- **[research/EXPERIMENT_REGISTRY.md](research/EXPERIMENT_REGISTRY.md)** - Experiment index with W&B links
- **[research/RESEARCH_LOG.md](research/RESEARCH_LOG.md)** - Chronological research diary
- **[research/LITERATURE_NOTES.md](research/LITERATURE_NOTES.md)** - Paper notes and references
- **[research/experiments/](research/experiments/)** - Individual experiment records

**Experiment Naming:** `MP-{METHOD}-{NUMBER}`
- Example: `MP-VQ-001`, `MP-KL-001`, `MP-LDM-001`

---

## 🎓 Research Background

This project investigates whether alternative deep-learning architectures can improve upon a conventional Convolutional Autoencoder (CAE) baseline for:
1. Reconstruction quality of thermal imagery
2. Preservation of thermal boundaries
3. Unsupervised mixed-pixel detection

Candidate architectures include:
- Convolutional Autoencoder (CAE) - Baseline
- Latent Diffusion Models (LDM)
- Continuous Feature Convolution (CFC)
- Context Clusters (CoC)

See [.kiro/steering/product.md](.kiro/steering/product.md) for detailed research context.