"""
VQ Autoencoder TPU Training Script

Multi-device training for all 8 TPU cores.
Implements Stages 4-6 of VQ TPU migration.
"""

import os
import sys
from pathlib import Path
import argparse
import json
from typing import Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F

# Add src to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Import PyTorch/XLA
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.distributed.xla_multiprocessing as xmp
import torch_xla.distributed.parallel_loader as pl

# Import project modules
# Note: When src/ is added to sys.path, modules become top-level imports (no src. prefix)
from models.ldm.first_stage.vq.model import VQAutoencoder
from data.thermal_dataset import ThermalImageDataset

# W&B tracking (optional)
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("⚠️  wandb not installed. Training will continue without tracking.")


class ThermalDatasetWrapper(Dataset):
    """
    Wrapper around ThermalImageDataset to return only images (no labels/metadata).
    Converts images to tensors and ensures correct format for VQ training.
    """
    def __init__(self, thermal_dataset):
        self.thermal_dataset = thermal_dataset
        
    def __len__(self):
        return len(self.thermal_dataset)
    
    def __getitem__(self, idx):
        sample = self.thermal_dataset[idx]
        image = sample['image']  # numpy array from ThermalImageDataset
        
        # Convert to tensor if not already
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image).float()
        
        # Ensure correct shape: [C, H, W]
        if len(image.shape) == 2:
            # Grayscale [H, W] -> [1, H, W]
            image = image.unsqueeze(0)
        elif len(image.shape) == 3 and image.shape[2] in [1, 3]:
            # [H, W, C] -> [C, H, W]
            image = image.permute(2, 0, 1)
        
        # Normalize to [0, 1] if not already
        if image.max() > 1.0:
            image = image / 255.0
        
        return image


def create_data_loaders(config: Dict[str, Any], rank: int):
    """
    Create distributed data loaders for training and validation.
    
    Uses DistributedSampler + ParallelLoader pattern with real ThermalImageDataset.
    """
    # Load full thermal dataset
    xm.master_print(f"Loading dataset from: {config['dataset_path']}")
    
    full_dataset = ThermalImageDataset(
        root_dir=config['dataset_path'],
        load_mode='grayscale',  # VQ expects single-channel
        return_path=False
    )
    
    xm.master_print(f"Total images in dataset: {len(full_dataset)}")
    
    # Create train/val split (80/20)
    from torch.utils.data import random_split
    
    train_size = int(config.get('train_split', 0.8) * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    # Use fixed seed for reproducible splits
    generator = torch.Generator().manual_seed(config.get('seed', 42))
    
    train_thermal, val_thermal = random_split(
        full_dataset,
        [train_size, val_size],
        generator=generator
    )
    
    # Wrap datasets to handle image format conversion
    train_dataset = ThermalDatasetWrapper(train_thermal)
    val_dataset = ThermalDatasetWrapper(val_thermal)
    
    xm.master_print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create distributed samplers
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        train_dataset,
        num_replicas=xm.xrt_world_size(),
        rank=xm.get_ordinal(),
        shuffle=True
    )
    
    val_sampler = torch.utils.data.distributed.DistributedSampler(
        val_dataset,
        num_replicas=xm.xrt_world_size(),
        rank=xm.get_ordinal(),
        shuffle=False
    )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        batch_size=config['batch_size'],
        num_workers=config.get('num_workers', 0),
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        sampler=val_sampler,
        batch_size=config['batch_size'],
        num_workers=config.get('num_workers', 0),
        drop_last=False
    )
    
    return train_loader, val_loader, train_sampler, val_sampler


def validate(model, val_loader, device, epoch):
    """
    Run validation and aggregate metrics across all processes.
    """
    model.eval()
    
    local_loss_sum = 0.0
    local_recon_loss_sum = 0.0
    local_vq_loss_sum = 0.0
    local_sample_count = 0
    
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            outputs = model(batch)
            
            batch_size = batch.size(0)
            local_loss_sum += (outputs['recon_loss'] + outputs['vq_loss'] + outputs['commitment_loss']).item() * batch_size
            local_recon_loss_sum += outputs['recon_loss'].item() * batch_size
            local_vq_loss_sum += outputs['vq_loss'].item() * batch_size
            local_sample_count += batch_size
    
    # Aggregate across all processes
    global_loss_sum = xm.mesh_reduce('val_loss_sum', local_loss_sum, sum)
    global_recon_loss_sum = xm.mesh_reduce('val_recon_loss_sum', local_recon_loss_sum, sum)
    global_vq_loss_sum = xm.mesh_reduce('val_vq_loss_sum', local_vq_loss_sum, sum)
    global_sample_count = xm.mesh_reduce('val_sample_count', local_sample_count, sum)
    
    # Calculate global metrics
    global_loss = global_loss_sum / global_sample_count if global_sample_count > 0 else 0.0
    global_recon_loss = global_recon_loss_sum / global_sample_count if global_sample_count > 0 else 0.0
    global_vq_loss = global_vq_loss_sum / global_sample_count if global_sample_count > 0 else 0.0
    
    # Only master prints
    xm.master_print(f"[Epoch {epoch}] Validation:")
    xm.master_print(f"  Total Loss: {global_loss:.6f}")
    xm.master_print(f"  Recon Loss: {global_recon_loss:.6f}")
    xm.master_print(f"  VQ Loss: {global_vq_loss:.6f}")
    xm.master_print(f"  Samples: {global_sample_count}")
    
    return {
        'val_loss': global_loss,
        'val_recon_loss': global_recon_loss,
        'val_vq_loss': global_vq_loss,
        'val_samples': global_sample_count
    }


def save_checkpoint(model, optimizer, scheduler, epoch, best_val_loss, config, checkpoint_dir):
    """
    Save checkpoint (master process only).
    """
    if not xm.is_master_ordinal():
        return
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Save XLA checkpoint
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_val_loss': best_val_loss,
        'config': config
    }
    
    checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch}.pth")
    xm.save(checkpoint, checkpoint_path)
    xm.master_print(f"✓ Checkpoint saved: {checkpoint_path}")
    
    # Also save best model
    best_path = os.path.join(checkpoint_dir, "best_model.pth")
    xm.save(checkpoint, best_path)
    
    # Save CPU-portable version
    cpu_state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
    cpu_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch}_cpu.pth")
    torch.save({'model_state_dict': cpu_state_dict, 'epoch': epoch, 'config': config}, cpu_path)
    xm.master_print(f"✓ CPU checkpoint saved: {cpu_path}")


def train_vq_tpu(rank, config):
    """
    Main training function for one TPU core.
    
    Args:
        rank: Process rank (0-7 for TPU v5e-8)
        config: Training configuration dict
    """
    # Set random seed
    torch.manual_seed(config.get('seed', 42))
    
    # Acquire TPU device for this process
    device = xm.xla_device()
    
    is_master = xm.is_master_ordinal()
    
    # Initialize W&B on master process only
    wandb_run = None
    if is_master and WANDB_AVAILABLE and config.get('use_wandb', False):
        try:
            # Check if API key is set
            if 'WANDB_API_KEY' in os.environ or os.environ.get('WANDB_MODE') != 'disabled':
                wandb_run = wandb.init(
                    project=config.get('wandb_project', 'mixed-pixel-detection'),
                    name=config.get('wandb_name', f"vq-tpu-{config.get('experiment_id', 'train')}"),
                    config=config,
                    tags=['vq', 'tpu', 'autoencoder'],
                    mode=config.get('wandb_mode', 'online')
                )
                xm.master_print("✓ W&B tracking initialized")
                xm.master_print(f"📊 View run at: {wandb_run.get_url()}")
            else:
                xm.master_print("ℹ️  W&B tracking disabled (no API key or mode=disabled)")
        except Exception as e:
            xm.master_print(f"⚠️  W&B initialization failed: {e}")
            xm.master_print("   Training will continue without tracking.")
            wandb_run = None
    
    if is_master:
        print("="*60)
        print("VQ AUTOENCODER TPU TRAINING")
        print("="*60)
        print(f"World size: {xm.xrt_world_size()}")
        print(f"Device: {device}")
        print(f"W&B tracking: {'ENABLED' if wandb_run else 'DISABLED'}")
        print(f"Config: {json.dumps(config, indent=2)}")
        print("="*60)
    
    # Create model
    xm.master_print("\n--- Model Initialization ---")
    model = VQAutoencoder(
        in_channels=config.get('in_channels', 1),
        hidden_dims=config.get('hidden_dims', [32, 64, 128, 256]),
        latent_dim=config.get('latent_dim', 4),
        num_embeddings=config.get('num_embeddings', 1024),
        embedding_dim=config.get('embedding_dim', 4),
        commitment_cost=config.get('commitment_cost', 0.25)
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    xm.master_print(f"✓ Model created: {total_params:,} parameters")
    
    # Create optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.get('learning_rate', 2.5e-4)
    )
    
    # Create scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=config.get('patience', 10),
        verbose=False
    )
    
    # Create data loaders
    xm.master_print("\n--- Data Loading ---")
    train_loader, val_loader, train_sampler, val_sampler = create_data_loaders(config, rank)
    
    # Wrap with ParallelLoader
    para_train_loader = pl.ParallelLoader(train_loader, [device])
    train_device_loader = para_train_loader.per_device_loader(device)
    
    para_val_loader = pl.ParallelLoader(val_loader, [device])
    val_device_loader = para_val_loader.per_device_loader(device)
    
    # Calculate expected batches
    train_batches_per_process = len(train_loader)
    val_batches_per_process = len(val_loader)
    
    xm.master_print(f"✓ Train batches per process: {train_batches_per_process}")
    xm.master_print(f"✓ Val batches per process: {val_batches_per_process}")
    xm.master_print(f"✓ Global batch size: {config['batch_size'] * xm.xrt_world_size()}")
    
    # Training loop
    xm.master_print("\n--- Training ---")
    best_val_loss = float('inf')
    
    for epoch in range(config.get('num_epochs', 10)):
        # Update sampler epoch for shuffling
        train_sampler.set_epoch(epoch)
        
        model.train()
        
        epoch_loss_sum = 0.0
        epoch_recon_loss_sum = 0.0
        epoch_vq_loss_sum = 0.0
        batch_count = 0
        
        for step, batch in enumerate(train_device_loader):
            batch = batch.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(batch)
            
            # Compute total loss
            total_loss = outputs['recon_loss'] + outputs['vq_loss'] + outputs['commitment_loss']
            
            # Backward
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.get('clip_grad_norm', 0.5))
            
            # Optimizer step (distributed)
            xm.optimizer_step(optimizer)
            
            # Accumulate metrics
            epoch_loss_sum += total_loss.item()
            epoch_recon_loss_sum += outputs['recon_loss'].item()
            epoch_vq_loss_sum += outputs['vq_loss'].item()
            batch_count += 1
            
            # Log periodically
            if step % config.get('log_interval', 50) == 0:
                xm.master_print(
                    f"[Epoch {epoch+1}/{config.get('num_epochs', 10)}] "
                    f"[Step {step}/{train_batches_per_process}] "
                    f"Loss: {total_loss.item():.6f} "
                    f"(Recon: {outputs['recon_loss'].item():.6f}, "
                    f"VQ: {outputs['vq_loss'].item():.6f})"
                )
        
        # Epoch summary
        avg_loss = epoch_loss_sum / batch_count if batch_count > 0 else 0.0
        avg_recon_loss = epoch_recon_loss_sum / batch_count if batch_count > 0 else 0.0
        avg_vq_loss = epoch_vq_loss_sum / batch_count if batch_count > 0 else 0.0
        
        xm.master_print(f"\n[Epoch {epoch+1}] Training Summary:")
        xm.master_print(f"  Avg Loss: {avg_loss:.6f}")
        xm.master_print(f"  Avg Recon Loss: {avg_recon_loss:.6f}")
        xm.master_print(f"  Avg VQ Loss: {avg_vq_loss:.6f}")
        
        # Validation
        val_metrics = validate(model, val_device_loader, device, epoch+1)
        val_loss = val_metrics['val_loss']
        
        # Log to W&B (master process only)
        if wandb_run:
            wandb_run.log({
                'epoch': epoch + 1,
                'train/loss': avg_loss,
                'train/recon_loss': avg_recon_loss,
                'train/vq_loss': avg_vq_loss,
                'val/loss': val_loss,
                'val/recon_loss': val_metrics['val_recon_loss'],
                'val/vq_loss': val_metrics['val_vq_loss'],
                'learning_rate': optimizer.param_groups[0]['lr']
            })
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Save checkpoint if best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            xm.master_print(f"✓ New best validation loss: {best_val_loss:.6f}")
            
            checkpoint_dir = config.get('checkpoint_dir', '/kaggle/working/checkpoints')
            save_checkpoint(model, optimizer, scheduler, epoch+1, best_val_loss, config, checkpoint_dir)
        
        # Periodic checkpoint
        if (epoch + 1) % config.get('checkpoint_interval', 10) == 0:
            checkpoint_dir = config.get('checkpoint_dir', '/kaggle/working/checkpoints')
            save_checkpoint(model, optimizer, scheduler, epoch+1, best_val_loss, config, checkpoint_dir)
    
    xm.master_print("\n" + "="*60)
    xm.master_print("✓ TRAINING COMPLETE")
    xm.master_print(f"✓ Best validation loss: {best_val_loss:.6f}")
    xm.master_print("="*60)
    
    # Finish W&B run
    if wandb_run:
        wandb_run.finish()
        xm.master_print("✓ W&B run finished")


def main():
    parser = argparse.ArgumentParser(description='VQ Autoencoder TPU Training')
    parser.add_argument('--dataset_path', type=str, required=True, help='Path to dataset directory (e.g., src/datasets/No_Mixed)')
    parser.add_argument('--batch_size', type=int, default=4, help='Per-core batch size')
    parser.add_argument('--num_epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=2.5e-4, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader workers')
    parser.add_argument('--checkpoint_dir', type=str, default='/kaggle/working/checkpoints', help='Checkpoint directory')
    parser.add_argument('--log_interval', type=int, default=50, help='Log every N steps')
    parser.add_argument('--train_split', type=float, default=0.8, help='Train split ratio')
    
    # W&B arguments
    parser.add_argument('--use_wandb', action='store_true', help='Enable W&B tracking')
    parser.add_argument('--wandb_project', type=str, default='mixed-pixel-detection', help='W&B project name')
    parser.add_argument('--wandb_name', type=str, default=None, help='W&B run name')
    parser.add_argument('--wandb_mode', type=str, default='online', choices=['online', 'offline', 'disabled'], help='W&B mode')
    parser.add_argument('--experiment_id', type=str, default='vq-tpu-train', help='Experiment identifier')
    
    args = parser.parse_args()
    
    # Create config dict
    config = {
        'dataset_path': args.dataset_path,
        'batch_size': args.batch_size,
        'num_epochs': args.num_epochs,
        'learning_rate': args.learning_rate,
        'num_workers': args.num_workers,
        'checkpoint_dir': args.checkpoint_dir,
        'log_interval': args.log_interval,
        'train_split': args.train_split,
        'seed': 42,
        'clip_grad_norm': 0.5,
        'patience': 10,
        'checkpoint_interval': 10,
        # Model config
        'in_channels': 1,
        'hidden_dims': [32, 64, 128, 256],
        'latent_dim': 4,
        'num_embeddings': 1024,
        'embedding_dim': 4,
        'commitment_cost': 0.25,
        # W&B config
        'use_wandb': args.use_wandb,
        'wandb_project': args.wandb_project,
        'wandb_name': args.wandb_name or f"vq-tpu-{args.experiment_id}",
        'wandb_mode': args.wandb_mode,
        'experiment_id': args.experiment_id
    }
    
    print("\nLaunching TPU training with 8 processes...")
    print(f"Config: {json.dumps(config, indent=2)}")
    
    # Launch training across 8 TPU cores
    xmp.spawn(
        train_vq_tpu,
        args=(config,),
        nprocs=8,
        start_method='fork'
    )
    
    print("\n✓ All processes completed")


if __name__ == "__main__":
    main()
