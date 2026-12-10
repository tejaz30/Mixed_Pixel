"""
Git metadata utilities for experiment reproducibility.
"""

import subprocess
from pathlib import Path
from typing import Optional, Dict, Any


def get_git_info(repo_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """
    Get Git repository information for reproducibility.
    
    Args:
        repo_path: Path to git repository (defaults to cwd)
    
    Returns:
        Dict with git info or None if not a git repo
    """
    if repo_path is None:
        repo_path = Path.cwd()
    else:
        repo_path = Path(repo_path)
    
    try:
        # Check if git repo
        subprocess.run(
            ["git", "rev-parse", "--git-dir"],
            cwd=repo_path,
            check=True,
            capture_output=True,
            text=True
        )
        
        # Get commit hash
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True
        ).stdout.strip()
        
        # Get branch
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True
        ).stdout.strip()
        
        # Check for uncommitted changes
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True
        ).stdout.strip()
        
        has_uncommitted = bool(status)
        
        # Get remote URL (if exists)
        try:
            remote = subprocess.run(
                ["git", "config", "--get", "remote.origin.url"],
                cwd=repo_path,
                capture_output=True,
                text=True,
                check=True
            ).stdout.strip()
        except:
            remote = None
        
        git_info = {
            "repo_path": str(repo_path),
            "commit": commit,
            "branch": branch,
            "has_uncommitted_changes": has_uncommitted,
            "remote_url": remote
        }
        
        if has_uncommitted:
            print(f"⚠️  Warning: Repository has uncommitted changes")
            print(f"    Commit {commit[:8]} may not fully reproduce this run")
        
        return git_info
        
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Not a git repo or git not available
        return None


def save_git_patch(output_path: Path, repo_path: Optional[Path] = None):
    """
    Save git diff as patch file for exact reproducibility.
    
    Useful when running experiments with uncommitted changes.
    
    Args:
        output_path: Where to save patch file
        repo_path: Path to git repository
    """
    repo_path = repo_path or Path.cwd()
    
    try:
        # Get diff of uncommitted changes
        diff = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True
        ).stdout
        
        if diff:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(diff)
            print(f"✓ Saved git patch to: {output_path}")
            return True
        else:
            print("No uncommitted changes to save")
            return False
            
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"⚠️  Failed to save git patch: {e}")
        return False


def get_git_commit_message(repo_path: Optional[Path] = None) -> Optional[str]:
    """Get the most recent commit message."""
    repo_path = repo_path or Path.cwd()
    
    try:
        message = subprocess.run(
            ["git", "log", "-1", "--pretty=%B"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True
        ).stdout.strip()
        
        return message
        
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
