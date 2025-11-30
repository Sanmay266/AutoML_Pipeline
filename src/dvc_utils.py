"""
DVC utilities for data versioning and pipeline management.
"""
import subprocess
import os
from pathlib import Path
import hashlib
import json
from datetime import datetime


def init_dvc(remote_url: str | None = None, remote_name: str = "storage"):
    """
    Initialize DVC in the project.
    
    Args:
        remote_url: Remote storage URL (s3://bucket/path, gs://bucket/path, etc.)
        remote_name: Name for the remote
    """
    # Initialize DVC
    subprocess.run(["dvc", "init"], check=True)
    print("✅ DVC initialized")
    
    # Add remote if provided
    if remote_url:
        subprocess.run(["dvc", "remote", "add", "-d", remote_name, remote_url], check=True)
        print(f"✅ Remote '{remote_name}' added: {remote_url}")


def track_data(data_path: str, message: str | None = None):
    """
    Track a data file or directory with DVC.
    
    Args:
        data_path: Path to data file or directory
        message: Optional commit message
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data path not found: {data_path}")
    
    # Add to DVC
    subprocess.run(["dvc", "add", str(path)], check=True)
    print(f"✅ Tracked with DVC: {data_path}")
    
    # Add .dvc file to git
    dvc_file = f"{data_path}.dvc"
    subprocess.run(["git", "add", dvc_file, ".gitignore"], check=True)
    
    if message:
        subprocess.run(["git", "commit", "-m", message], check=True)
        print(f"✅ Committed: {message}")


def push_data(remote: str | None = None):
    """Push tracked data to remote storage."""
    cmd = ["dvc", "push"]
    if remote:
        cmd.extend(["-r", remote])
    subprocess.run(cmd, check=True)
    print("✅ Data pushed to remote")


def pull_data(remote: str | None = None):
    """Pull tracked data from remote storage."""
    cmd = ["dvc", "pull"]
    if remote:
        cmd.extend(["-r", remote])
    subprocess.run(cmd, check=True)
    print("✅ Data pulled from remote")


def get_data_hash(data_path: str) -> str:
    """Get MD5 hash of a data file for versioning."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {data_path}")
    
    hash_md5 = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def create_data_version_tag(data_path: str, version: str | None = None):
    """
    Create a git tag for a data version.
    
    Args:
        data_path: Path to the tracked data
        version: Version string (default: timestamp-based)
    """
    if version is None:
        version = datetime.now().strftime("data-v%Y%m%d-%H%M%S")
    
    data_hash = get_data_hash(data_path)[:8]
    tag_name = f"{version}-{data_hash}"
    
    subprocess.run(["git", "tag", "-a", tag_name, "-m", f"Data version: {tag_name}"], check=True)
    print(f"✅ Created tag: {tag_name}")
    return tag_name


def checkout_data_version(tag: str):
    """Checkout a specific data version by tag."""
    subprocess.run(["git", "checkout", tag], check=True)
    subprocess.run(["dvc", "checkout"], check=True)
    print(f"✅ Checked out data version: {tag}")


def list_data_versions() -> list[str]:
    """List all data version tags."""
    result = subprocess.run(
        ["git", "tag", "-l", "data-v*"],
        capture_output=True,
        text=True,
        check=True
    )
    tags = result.stdout.strip().split("\n")
    return [t for t in tags if t]


class DataVersionInfo:
    """Track data version metadata."""
    
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.info_file = f"{data_path}.version.json"
    
    def save(self, description: str = "", extra_metadata: dict | None = None):
        """Save version info."""
        info = {
            "path": self.data_path,
            "hash": get_data_hash(self.data_path),
            "timestamp": datetime.now().isoformat(),
            "description": description,
            **(extra_metadata or {})
        }
        with open(self.info_file, "w") as f:
            json.dump(info, f, indent=2)
        print(f"✅ Version info saved: {self.info_file}")
        return info
    
    def load(self) -> dict | None:
        """Load version info."""
        if not Path(self.info_file).exists():
            return None
        with open(self.info_file) as f:
            return json.load(f)
