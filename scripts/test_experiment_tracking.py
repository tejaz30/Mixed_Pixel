"""
Test script for experiment tracking infrastructure.

This script verifies that all tracking components work correctly:
- ExperimentTracker initialization and logging
- Git metadata capture
- Configuration tracking
- Metrics logging
- Image logging
- Artifact tracking

Usage:
    python scripts/test_experiment_tracking.py [--mode online|offline|disabled]
"""

import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

import argparse
import torch
import numpy as np
from PIL import Image

from utils.experiment_tracker import ExperimentTracker
from utils.git_utils import get_git_info


def create_dummy_image():
    """Create a dummy image for testing."""
    # Create random 64x64 RGB image
    array = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    return Image.fromarray(array)


def test_git_info():
    """Test Git metadata capture."""
    print("\n" + "="*70)
    print("TEST 1: Git Information")
    print("="*70)
    
    git_info = get_git_info(str(project_root))
    
    print(f"Repository Path: {git_info['repo_path']}")
    print(f"Commit Hash: {git_info['commit']}")
    print(f"Branch: {git_info['branch']}")
    print(f"Has uncommitted changes: {git_info['has_uncommitted_changes']}")
    print(f"Remote URL: {git_info.get('remote_url', 'N/A')}")
    
    if git_info['has_uncommitted_changes']:
        print("⚠️  WARNING: Repository has uncommitted changes")
    else:
        print("✓ Repository is clean")
    
    return True


def test_tracker_initialization(mode='offline'):
    """Test ExperimentTracker initialization."""
    print("\n" + "="*70)
    print(f"TEST 2: Tracker Initialization (mode={mode})")
    print("="*70)
    
    config = {
        'experiment': {
            'name': 'test_experiment',
            'id': 'TEST-001'
        },
        'model': {
            'type': 'test_model',
            'param1': 42,
            'param2': 'value'
        },
        'training': {
            'learning_rate': 1e-4,
            'batch_size': 8
        }
    }
    
    try:
        tracker = ExperimentTracker(
            project="mixed-pixel-detection-test",
            name="test_experiment",
            config=config,
            mode=mode,
            tags=['test', 'verification']
        )
        print(f"✓ Tracker initialized successfully (mode={mode})")
        
        if mode != 'disabled':
            print(f"  Run ID: {tracker.run.id if tracker.run else 'N/A'}")
            print(f"  Run URL: {tracker.run.url if tracker.run else 'N/A'}")
        
        return tracker
    
    except Exception as e:
        print(f"✗ Tracker initialization failed: {e}")
        return None


def test_config_logging(tracker):
    """Test configuration logging."""
    print("\n" + "="*70)
    print("TEST 3: Configuration Logging")
    print("="*70)
    
    if tracker is None:
        print("⊘ Skipped (tracker not initialized)")
        return False
    
    try:
        additional_config = {
            'hardware': {
                'device': 'cpu',
                'num_gpus': 0
            },
            'dataset': {
                'name': 'test_dataset',
                'size': 100
            }
        }
        
        tracker.log_config(additional_config)
        print("✓ Configuration logged successfully")
        return True
    
    except Exception as e:
        print(f"✗ Configuration logging failed: {e}")
        return False


def test_metrics_logging(tracker):
    """Test metrics logging."""
    print("\n" + "="*70)
    print("TEST 4: Metrics Logging")
    print("="*70)
    
    if tracker is None:
        print("⊘ Skipped (tracker not initialized)")
        return False
    
    try:
        # Simulate training metrics for 5 epochs
        for epoch in range(1, 6):
            metrics = {
                'epoch': epoch,
                'train/loss': 1.0 / epoch,  # Decreasing loss
                'val/loss': 1.1 / epoch,
                'learning_rate': 1e-4 * (0.9 ** epoch)
            }
            
            tracker.log_metrics(metrics, step=epoch)
            print(f"  Epoch {epoch}: loss={metrics['train/loss']:.4f}")
        
        print("✓ Metrics logged successfully (5 epochs)")
        return True
    
    except Exception as e:
        print(f"✗ Metrics logging failed: {e}")
        return False


def test_image_logging(tracker):
    """Test image logging."""
    print("\n" + "="*70)
    print("TEST 5: Image Logging")
    print("="*70)
    
    if tracker is None:
        print("⊘ Skipped (tracker not initialized)")
        return False
    
    try:
        # Create dummy images
        images = {
            'original': create_dummy_image(),
            'reconstruction': create_dummy_image(),
            'difference': create_dummy_image()
        }
        
        tracker.log_images(images, step=1, caption="Test reconstruction")
        print(f"✓ Images logged successfully ({len(images)} images)")
        return True
    
    except Exception as e:
        print(f"✗ Image logging failed: {e}")
        return False


def test_git_logging(tracker):
    """Test Git metadata logging."""
    print("\n" + "="*70)
    print("TEST 6: Git Metadata Logging")
    print("="*70)
    
    if tracker is None:
        print("⊘ Skipped (tracker not initialized)")
        return False
    
    try:
        tracker.log_git_info(repo_path=str(project_root))
        print("✓ Git metadata logged successfully")
        return True
    
    except Exception as e:
        print(f"✗ Git metadata logging failed: {e}")
        return False


def test_dataset_logging(tracker):
    """Test dataset information logging."""
    print("\n" + "="*70)
    print("TEST 7: Dataset Information Logging")
    print("="*70)
    
    if tracker is None:
        print("⊘ Skipped (tracker not initialized)")
        return False
    
    try:
        tracker.log_dataset_info(
            name="test_thermal_dataset",
            train_samples=800,
            val_samples=200,
            split_ratio=0.8,
            version="v1.0"
        )
        print("✓ Dataset information logged successfully")
        return True
    
    except Exception as e:
        print(f"✗ Dataset information logging failed: {e}")
        return False


def test_model_logging(tracker):
    """Test model information logging."""
    print("\n" + "="*70)
    print("TEST 8: Model Information Logging")
    print("="*70)
    
    if tracker is None:
        print("⊘ Skipped (tracker not initialized)")
        return False
    
    try:
        # Create dummy model
        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(3, 64, 3)
                self.conv2 = torch.nn.Conv2d(64, 128, 3)
                self.fc = torch.nn.Linear(128, 10)
        
        model = DummyModel()
        tracker.log_model_info(model)
        
        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        print(f"✓ Model information logged successfully ({num_params:,} parameters)")
        return True
    
    except Exception as e:
        print(f"✗ Model information logging failed: {e}")
        return False


def test_artifact_logging(tracker):
    """Test artifact logging."""
    print("\n" + "="*70)
    print("TEST 9: Artifact Logging")
    print("="*70)
    
    if tracker is None:
        print("⊘ Skipped (tracker not initialized)")
        return False
    
    try:
        # Create dummy checkpoint file
        checkpoint_path = project_root / 'test_checkpoint.pth'
        torch.save({'epoch': 10, 'loss': 0.5}, checkpoint_path)
        
        tracker.log_artifact(checkpoint_path, artifact_type='model')
        print(f"✓ Artifact logged successfully: {checkpoint_path.name}")
        
        # Cleanup
        checkpoint_path.unlink()
        return True
    
    except Exception as e:
        print(f"✗ Artifact logging failed: {e}")
        # Cleanup on error
        if checkpoint_path.exists():
            checkpoint_path.unlink()
        return False


def run_all_tests(mode='offline'):
    """Run all tracking tests."""
    print("\n" + "="*70)
    print("EXPERIMENT TRACKING VERIFICATION TEST")
    print(f"Mode: {mode}")
    print("="*70)
    
    results = {}
    
    # Test 1: Git info (independent)
    results['git_info'] = test_git_info()
    
    # Test 2: Tracker initialization
    tracker = test_tracker_initialization(mode)
    results['tracker_init'] = tracker is not None
    
    # Remaining tests depend on tracker
    if tracker:
        results['config_logging'] = test_config_logging(tracker)
        results['metrics_logging'] = test_metrics_logging(tracker)
        results['image_logging'] = test_image_logging(tracker)
        results['git_logging'] = test_git_logging(tracker)
        results['dataset_logging'] = test_dataset_logging(tracker)
        results['model_logging'] = test_model_logging(tracker)
        results['artifact_logging'] = test_artifact_logging(tracker)
        
        # Finish tracker
        print("\n" + "="*70)
        print("Finishing tracker...")
        print("="*70)
        tracker.finish(exit_code=0)
        print("✓ Tracker finished successfully")
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, passed_flag in results.items():
        status = "✓ PASS" if passed_flag else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    print(f"\nTotal: {passed}/{total} tests passed ({100*passed/total:.1f}%)")
    
    if passed == total:
        print("\n🎉 All tests passed! Experiment tracking is working correctly.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the output above.")
        return 1


def main():
    """Main test entry point."""
    parser = argparse.ArgumentParser(
        description="Test experiment tracking infrastructure"
    )
    parser.add_argument(
        '--mode',
        choices=['online', 'offline', 'disabled'],
        default='offline',
        help='W&B tracking mode (default: offline)'
    )
    
    args = parser.parse_args()
    
    exit_code = run_all_tests(mode=args.mode)
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
