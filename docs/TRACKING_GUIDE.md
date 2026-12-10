# Experiment Tracking Guide

## Overview

The Mixed Pixel project uses **Weights & Biases (W&B)** for automated experiment tracking, combined with Git versioning and human-readable Markdown research logs.

Every training run is automatically tracked with:
- Full configuration (hyperparameters, architecture, dataset)
- Training/validation metrics per epoch
- Git commit hash and branch
- Dataset information and split
- Model architecture and parameter count
- Best checkpoint metadata
- System information

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

This includes `wandb>=0.16.0`.

### 2. Login to W&B (First Time Only)

```bash
wandb login
```

Enter your API key from https://wandb.ai/authorize

### 3. Run Training with Tracking

Tracking is **enabled by default** in all training scripts.

```bash
python scripts/train_kl.py --config configs/experiment1/kl_autoencoder.yaml
```

Metrics will be logged to W&B project: `mixed-pixel-detection`

---

## Tracking Modes

### Online Mode (Default)
Logs are uploaded to W&B cloud in real-time.
```python
tracker = ExperimentTracker(
    project="mixed-pixel-detection",
    name="my_experiment",
    config=config,
    mode="online"  # Default
)
```

### Offline Mode
Logs are saved locally, can sync later.
```python
mode="offline"
```

Then sync later:
```bash
wandb sync wandb/offline-run-*
```

### Disabled Mode
No tracking (for debugging only).
```python
mode="disabled"
```

Or disable via trainer:
```python
trainer = Trainer(config, model_type, enable_tracking=False)
```

---

## What Gets Tracked

### Automatically Logged

**Configuration:**
- All hyperparameters from YAML config
- Model architecture parameters
- Training settings (LR, batch size, optimizer, etc.)
- Data settings (dataset, split, augmentation)

**Per Epoch:**
- Training loss (total + component losses)
- Validation loss (total + component losses)
- Learning rate
- Epoch time
- Model-specific metrics:
  - KL divergence (KL autoencoder)
  - VQ loss, commitment loss, codebook usage, perplexity (VQ autoencoder)

**Metadata:**
- Git commit hash
- Git branch
- Uncommitted changes warning
- Dataset size and split
- Model parameter count
- System information (GPU, CUDA version)

**Events:**
- Best model updates
- Early stopping triggers
- Learning rate reductions

**Summary (at training end):**
- Total training time
- Epochs completed
- Best validation loss
- Best epoch

### Manual Logging (Optional)

Log additional images:
```python
from PIL import Image

images = {
    'original': Image.open('orig.png'),
    'reconstruction': Image.open('recon.png')
}

tracker.log_images(images, step=epoch, caption="Sample reconstructions")
```

Log artifacts:
```python
tracker.log_artifact('path/to/checkpoint.pth', artifact_type='model')
```

---

## Experiment Naming Convention

Format: `MP-{METHOD}-{NUMBER}`

Examples:
- `MP-CAE-001` - First CAE experiment
- `MP-KL-001` - First KL autoencoder experiment
- `MP-VQ-002` - Second VQ autoencoder experiment
- `MP-LDM-001` - First LDM experiment

This naming convention:
- Groups experiments by method
- Maintains chronological order
- Enables easy comparison across methods

---

## Research Documentation Workflow

Automated tracking (W&B) complements human-written research records:

### 1. Before Experiment
Create experiment record from template:
```bash
cp research/templates/EXPERIMENT_TEMPLATE.md research/experiments/MP-VQ-001.md
```

Fill in:
- Research question
- Hypothesis
- Experiment design
- Expected outcomes

### 2. During Training
W&B automatically tracks:
- Metrics
- Configuration
- System info
- Git state

### 3. After Training
Update experiment record:
- Results → observed metrics
- Analysis → what the results mean
- Conclusions → answer to research question
- Next steps → follow-up work

Add entry to `research/RESEARCH_LOG.md`:
```markdown
## 2024-01-15

### Activities
- Completed MP-VQ-001: VQ autoencoder baseline
- Training converged after 50 epochs

### Observations
- Codebook utilization: 17.4% (178/1024 codes active)
- Validation MSE: 0.0032

### Questions
- Is 17% codebook utilization sufficient?
- How does this compare to KL baseline?

### Next Steps
- Run KL baseline for comparison
```

Update `research/EXPERIMENT_REGISTRY.md`:
```markdown
| MP-VQ-001 | VQ Baseline | 2024-01-15 | Complete | [wandb_link] | [record](experiments/MP-VQ-001.md) |
```

---

## Viewing Results

### W&B Dashboard
1. Go to https://wandb.ai
2. Select project: `mixed-pixel-detection`
3. View runs, compare metrics, analyze trends

### Local Logs
If using offline mode, logs are in:
```
wandb/offline-run-{timestamp}/
```

### Research Records
Human-readable experiment records:
```
research/experiments/MP-{METHOD}-{NUMBER}.md
```

---

## Comparing Experiments

### In W&B
1. Select multiple runs
2. Click "Compare" button
3. View side-by-side metrics, configs, charts

### In Research Registry
Comparison table in `research/EXPERIMENT_REGISTRY.md` shows all experiments with links.

---

## Best Practices

### DO:
✓ Let tracking run automatically (don't disable unless debugging)  
✓ Use descriptive experiment names (MP-{METHOD}-{NUMBER})  
✓ Update research log after each experiment  
✓ Compare related experiments in W&B  
✓ Document unexpected results in research log  
✓ Keep Git repository clean (commit before long runs)

### DON'T:
✗ Run experiments with uncommitted changes (Git warning will show)  
✗ Disable tracking for real experiments (only for quick debugging)  
✗ Delete W&B runs (they're your research record)  
✗ Forget to update research documentation after training  
✗ Run experiments without filling out the experiment template first

---

## Troubleshooting

### "wandb: ERROR Unable to authenticate"
Run `wandb login` and enter API key.

### "wandb: ERROR Network error"
Use offline mode:
```python
mode="offline"
```

### "Uncommitted changes" warning
Commit your changes before training:
```bash
git add .
git commit -m "Prepare for experiment MP-VQ-001"
```

### Tracking slows down training
- Use offline mode (syncs later)
- Or disable image logging if enabled
- Metrics logging overhead is minimal (<1%)

### W&B run URL not showing
Check mode:
- `online`: URL shows immediately
- `offline`: No URL (sync later)
- `disabled`: No tracking

---

## Example: Complete Experiment Workflow

```bash
# 1. Create experiment record
cp research/templates/EXPERIMENT_TEMPLATE.md research/experiments/MP-VQ-002.md
# Edit experiment record with research question, hypothesis, design

# 2. Commit changes
git add research/experiments/MP-VQ-002.md configs/my_config.yaml
git commit -m "Prepare MP-VQ-002: Increased codebook size"

# 3. Run training (tracking automatic)
python scripts/train_vq.py --config configs/my_config.yaml

# 4. Training runs - W&B logs automatically
#    - Metrics every epoch
#    - Best model updates
#    - Final summary

# 5. After training completes
# Update experiment record:
#   - Results section with final metrics
#   - Analysis section with interpretation
#   - Conclusions section

# 6. Update research log
# Add entry to research/RESEARCH_LOG.md with:
#   - Date
#   - Activities (what you did)
#   - Observations (what you learned)
#   - Questions (what's unclear)
#   - Next steps

# 7. Update experiment registry
# Add row to research/EXPERIMENT_REGISTRY.md with W&B link

# 8. Commit documentation
git add research/
git commit -m "Document MP-VQ-002 results"
```

---

## Configuration Reference

### Trainer Arguments

```python
from training.trainer import Trainer

trainer = Trainer(
    config=config,                    # YAML config dict
    model_type='vq_autoencoder',      # or 'kl_autoencoder'
    enable_tracking=True,             # Enable W&B tracking (default: True)
    wandb_project='mixed-pixel-detection',  # W&B project name
    wandb_mode='online'               # 'online', 'offline', or 'disabled'
)
```

### ExperimentTracker API

```python
from utils.experiment_tracker import ExperimentTracker

# Initialize
tracker = ExperimentTracker(
    project="mixed-pixel-detection",
    name="experiment_name",
    config=config_dict,
    mode="online",  # or "offline", "disabled"
    tags=["vq", "baseline"]
)

# Log metrics
tracker.log_metrics({'loss': 0.5}, step=1)

# Log images
tracker.log_images({'recon': pil_image}, step=1, caption="Sample")

# Log artifacts
tracker.log_artifact('checkpoint.pth', artifact_type='model')

# Finish
tracker.finish(exit_code=0)
```

---

## Support

For tracking issues:
1. Check this guide
2. Check W&B docs: https://docs.wandb.ai/
3. Check `src/utils/experiment_tracker.py` for implementation

For research workflow questions, see `research/templates/EXPERIMENT_TEMPLATE.md`.

---
