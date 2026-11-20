import torch
import hashlib
from pathlib import Path
import json
import shutil
import sys

# Add the current directory to sys.path so we can import python
sys.path.append(str(Path(".").resolve()))

from python.model.checkpoint_registry import validate_warm_start

def repro_zc024():
    # Setup
    repo_root = Path("repro_zc024_dir")
    if repo_root.exists():
        shutil.rmtree(repo_root)
    repo_root.mkdir(exist_ok=True)
    docs = repo_root / "docs"
    docs.mkdir(exist_ok=True)
    
    ckpt_dir = repo_root / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "best_model.pt"
    
    # Create a dummy checkpoint
    # Architecture requirements: 12 blocks, 128 filters
    # python/model/checkpoint_registry.py:47
    # EXPECTED_ARCHITECTURE = {"num_blocks": 12, "num_filters": 128}
    # It might be easier to use an existing artifact or craft it precisely, 
    # but let's see if inspect_checkpoint complains about architecture first.
    
    weights = {
        "model": {"w": torch.tensor([1.0])},
        "num_blocks": 12,
        "num_filters": 128
    }
    torch.save(weights, ckpt_path)
    
    # Calculate hash
    ckpt_hash = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    
    # Register it
    registry = {
        "version": 1,
        "checkpoints": [
            {
                "path": "models/checkpoints/best_model.pt",
                "file": "models/checkpoints/best_model.pt",
                "sha256": ckpt_hash,
                "status": "verified",
                "designated_warm_start": True
            }
        ]
    }
    (docs / "checkpoint_registry.json").write_text(json.dumps(registry))
    
    # 1. Validate - should pass
    print("Running initial validation...")
    validate_warm_start(ckpt_path, repo_root=repo_root)
    print("Passed initial validation")
    
    # 2. Modify file
    print("Modifying checkpoint file...")
    torch.save({"model": {"w": torch.tensor([2.0])}, "num_blocks": 12, "num_filters": 128}, ckpt_path)
    
    # 3. Validate - should fail (but currently passes)
    print("Running validation after modification...")
    try:
        validate_warm_start(ckpt_path, repo_root=repo_root)
        print("FAILED: Passed validation despite hash mismatch")
    except Exception as e:
        print(f"Correctly failed with: {e}")

if __name__ == "__main__":
    repro_zc024()
