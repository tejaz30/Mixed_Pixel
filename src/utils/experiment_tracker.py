"""
Centralized experiment tracking using Weights & Biases.

Provides a unified interface for logging experiments across CAE, KL, VQ, 
AnoDDPM, and DDRM implementations.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
from datetime import datetime
import torch
import numpy as np

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not installed. Install with: pip install wandb")


class ExperimentTracker:
    """
    Centralized experiment tracking interface.
    
    Features:
    - W&B run initialization and management
    - Configuration logging
    - Metric logging (training, validation, evaluation)
    - Image and artifact logging
    - Git metadata capture
    - Offline mode support
    - Graceful degradation when W&B unavailable
    """
    
    def __init__(
        self,
        project_name: str = "mixed-pixel-detection",
        experiment_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
        notes: Optional[str] = None,
        enabled: bool = True,
        offline: bool = False,
        resume: Optional[str] = None
    ):
        """
        Initialize experiment tracker.
        
        Args:
            project_name: W&B project name
            experiment_name: Unique experiment name/ID
            config: Experiment configuration dict
            tags: List of tags for organization
            notes: Experiment description/notes
            enabled: Enable/disable tracking
            offline: Run in offline mode (sync later)
            resume: Resume from run ID (None, "allow", "must", "never", or run_id)
        """
        self.enabled = enabled and WANDB_AVAILABLE
        self.offline = offline
        self.project_name = project_name
        self.experiment_name = experiment_name or self._generate_exp_name()
        self.run = None
        self._log_buffer = []
        
        if not WANDB_AVAILABLE and enabled:
            print("⚠️  W&B not available. Tracking disabled.")
            print("    Install with: pip install wandb")
            self.enabled = False
        
        if self.enabled:
            self._init_wandb(
                project_name=project_name,
                name=self.experiment_name,
                config=config,
                tags=tags,
                notes=notes,
                resume=resume
            )
    
    def _generate_exp_name(self) -> str:
        """Generate unique experiment name."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"exp_{timestamp}"
    
    def _init_wandb(
        self,
        project_name: str,
        name: str,
        config: Optional[Dict],
        tags: Optional[List[str]],
        notes: Optional[str],
        resume: Optional[str]
    ):
        """Initialize W&B run."""
        try:
            # Set offline mode if requested
            if self.offline:
                os.environ["WANDB_MODE"] = "offline"
            
            self.run = wandb.init(
                project=project_name,
                name=name,
                config=config or {},
                tags=tags or [],
                notes=notes or "",
                resume=resume,
                reinit=True  # Allow multiple runs in same process
            )
            
            print(f"✓ W&B tracking initialized: {self.run.url}")
            
        except Exception as e:
            print(f"⚠️  W&B initialization failed: {e}")
            print(f"    Continuing without tracking.")
            self.enabled = False
            self.run = None
    
    def log_config(self, config: Dict[str, Any], prefix: str = ""):
        """
        Log experiment configuration.
        
        Args:
            config: Configuration dictionary
            prefix: Prefix for config keys
        """
        if not self.enabled or self.run is None:
            return
        
        try:
            # Flatten nested config if needed
            flat_config = self._flatten_dict(config, prefix)
            wandb.config.update(flat_config)
            
        except Exception as e:
            print(f"⚠️  Failed to log config: {e}")
    
    def log_metrics(
        self,
        metrics: Dict[str, Union[float, int]],
        step: Optional[int] = None,
        commit: bool = True
    ):
        """
        Log metrics to W&B.
        
        Args:
            metrics: Dictionary of metric_name: value
            step: Training step/epoch
            commit: Commit immediately (vs buffering)
        """
        if not self.enabled or self.run is None:
            return
        
        try:
            wandb.log(metrics, step=step, commit=commit)
            
        except Exception as e:
            print(f"⚠️  Failed to log metrics: {e}")
    
    def log_images(
        self,
        images: Dict[str, Any],
        step: Optional[int] = None,
        caption: Optional[str] = None
    ):
        """
        Log images to W&B.
        
        Args:
            images: Dict of {name: image_data}
                   image_data can be:
                   - PIL Image
                   - numpy array
                   - torch tensor
                   - path to image file
            step: Training step/epoch
            caption: Caption for images
        """
        if not self.enabled or self.run is None:
            return
        
        try:
            wandb_images = {}
            
            for name, img in images.items():
                # Convert to W&B Image
                if isinstance(img, torch.Tensor):
                    img = img.detach().cpu().numpy()
                
                wandb_images[name] = wandb.Image(
                    img,
                    caption=caption or name
                )
            
            wandb.log(wandb_images, step=step)
            
        except Exception as e:
            print(f"⚠️  Failed to log images: {e}")
    
    def log_artifact(
        self,
        artifact_path: Union[str, Path],
        artifact_type: str = "model",
        name: Optional[str] = None,
        metadata: Optional[Dict] = None
    ):
        """
        Log artifact (checkpoint, config, results) to W&B.
        
        Args:
            artifact_path: Path to artifact file/directory
            artifact_type: Type of artifact (model, dataset, results, etc.)
            name: Artifact name (defaults to filename)
            metadata: Additional metadata dict
        """
        if not self.enabled or self.run is None:
            return
        
        try:
            artifact_path = Path(artifact_path)
            name = name or artifact_path.stem
            
            artifact = wandb.Artifact(
                name=name,
                type=artifact_type,
                metadata=metadata or {}
            )
            
            if artifact_path.is_dir():
                artifact.add_dir(str(artifact_path))
            else:
                artifact.add_file(str(artifact_path))
            
            wandb.log_artifact(artifact)
            print(f"✓ Logged artifact: {name}")
            
        except Exception as e:
            print(f"⚠️  Failed to log artifact: {e}")
    
    def log_model_checkpoint(
        self,
        checkpoint_path: Union[str, Path],
        metrics: Optional[Dict[str, float]] = None,
        aliases: Optional[List[str]] = None
    ):
        """
        Log model checkpoint with metadata.
        
        Args:
            checkpoint_path: Path to checkpoint file
            metrics: Performance metrics for this checkpoint
            aliases: Aliases like ["best", "latest"]
        """
        metadata = {}
        if metrics:
            metadata["metrics"] = metrics
        
        self.log_artifact(
            artifact_path=checkpoint_path,
            artifact_type="model",
            metadata=metadata
        )
        
        # Also add aliases if provided
        if aliases and self.enabled and self.run:
            try:
                artifact = wandb.Artifact(
                    name=Path(checkpoint_path).stem,
                    type="model",
                    metadata=metadata
                )
                artifact.add_file(str(checkpoint_path))
                
                for alias in aliases:
                    self.run.log_artifact(artifact, aliases=[alias])
                    
            except Exception as e:
                print(f"⚠️  Failed to add aliases: {e}")
    
    def log_git_info(self, repo_path: Optional[Path] = None):
        """
        Log Git metadata for reproducibility.
        
        Args:
            repo_path: Path to git repository (defaults to cwd)
        """
        if not self.enabled or self.run is None:
            return
        
        try:
            from .git_utils import get_git_info
            
            git_info = get_git_info(repo_path)
            
            if git_info:
                wandb.config.update({
                    "git": git_info
                })
                print(f"✓ Logged git info: {git_info['commit'][:8]}")
            
        except Exception as e:
            print(f"⚠️  Failed to log git info: {e}")
    
    def log_dataset_info(self, dataset_info: Dict[str, Any]):
        """
        Log dataset metadata.
        
        Args:
            dataset_info: Dict with dataset details
                         (name, version, split, size, etc.)
        """
        if not self.enabled or self.run is None:
            return
        
        try:
            wandb.config.update({
                "dataset": dataset_info
            })
            
        except Exception as e:
            print(f"⚠️  Failed to log dataset info: {e}")
    
    def log_model_info(self, model: torch.nn.Module):
        """
        Log model architecture information.
        
        Args:
            model: PyTorch model
        """
        if not self.enabled or self.run is None:
            return
        
        try:
            # Count parameters
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            
            model_info = {
                "model/total_parameters": total_params,
                "model/trainable_parameters": trainable_params,
                "model/architecture": model.__class__.__name__
            }
            
            wandb.config.update(model_info)
            print(f"✓ Logged model info: {total_params:,} parameters")
            
        except Exception as e:
            print(f"⚠️  Failed to log model info: {e}")
    
    def watch_model(
        self,
        model: torch.nn.Module,
        log_freq: int = 1000,
        log_graph: bool = False
    ):
        """
        Watch model gradients and parameters.
        
        Args:
            model: PyTorch model
            log_freq: Logging frequency in steps
            log_graph: Log model graph
        """
        if not self.enabled or self.run is None:
            return
        
        try:
            wandb.watch(
                model,
                log="all",
                log_freq=log_freq,
                log_graph=log_graph
            )
            
        except Exception as e:
            print(f"⚠️  Failed to watch model: {e}")
    
    def mark_preempted(self):
        """Mark run as preempted (for resumption)."""
        if self.enabled and self.run:
            wandb.mark_preempting()
    
    def finish(self, exit_code: int = 0):
        """
        Finish W&B run.
        
        Args:
            exit_code: Exit code (0 for success)
        """
        if self.enabled and self.run:
            try:
                wandb.finish(exit_code=exit_code)
                print(f"✓ W&B run finished: {self.run.url}")
                
            except Exception as e:
                print(f"⚠️  Error finishing W&B run: {e}")
            
            finally:
                self.run = None
    
    def _flatten_dict(
        self,
        d: Dict,
        parent_key: str = '',
        sep: str = '/'
    ) -> Dict:
        """Flatten nested dictionary."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            
            if isinstance(v, dict):
                items.extend(
                    self._flatten_dict(v, new_key, sep=sep).items()
                )
            else:
                items.append((new_key, v))
        
        return dict(items)
    
    @property
    def run_id(self) -> Optional[str]:
        """Get current run ID."""
        if self.enabled and self.run:
            return self.run.id
        return None
    
    @property
    def run_url(self) -> Optional[str]:
        """Get current run URL."""
        if self.enabled and self.run:
            return self.run.url
        return None
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        if exc_type is not None:
            # Error occurred
            self.finish(exit_code=1)
        else:
            self.finish(exit_code=0)


# Convenience function
def create_tracker(
    experiment_name: str,
    config: Dict[str, Any],
    model_type: str,
    tags: Optional[List[str]] = None,
    offline: bool = False,
    **kwargs
) -> ExperimentTracker:
    """
    Create experiment tracker with standard setup.
    
    Args:
        experiment_name: Unique experiment ID
        config: Full experiment configuration
        model_type: "CAE", "KL", "VQ", "AnoDDPM", "DDRM", etc.
        tags: Additional tags
        offline: Run in offline mode
        **kwargs: Additional arguments for ExperimentTracker
    
    Returns:
        Initialized ExperimentTracker
    """
    # Build tags
    all_tags = [model_type]
    if tags:
        all_tags.extend(tags)
    
    tracker = ExperimentTracker(
        project_name="mixed-pixel-detection",
        experiment_name=experiment_name,
        config=config,
        tags=all_tags,
        offline=offline,
        **kwargs
    )
    
    # Log git info
    tracker.log_git_info()
    
    return tracker
