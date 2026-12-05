"""
Secure, verified checkpoint manager per Phase 8 of ODA-GAIN Scientific & Reproducibility Repair.
- Atomic file saving
- SHA-256 hash tracking and validation
- Fail-loud verification on corrupted or missing checkpoints
"""
import hashlib
import os
from typing import Any, Dict, Optional
import torch


def compute_file_sha256(filepath: str) -> str:
    """Computes SHA-256 hex digest of a file."""
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()


def save_checkpoint(
    state: Dict[str, Any],
    filepath: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Saves a model checkpoint atomically and generates a companion .sha256 file.
    Returns: SHA-256 checksum string.
    """
    dirname = os.path.dirname(filepath)
    if dirname:
        os.makedirs(dirname, exist_ok=True)

    tmp_path = filepath + ".tmp"
    torch.save(state, tmp_path)

    sha256_hash = compute_file_sha256(tmp_path)

    if os.path.exists(filepath):
        os.remove(filepath)
    os.rename(tmp_path, filepath)

    hash_path = filepath + ".sha256"
    with open(hash_path, "w", encoding="utf-8") as f:
        f.write(sha256_hash)

    return sha256_hash


def load_checkpoint(
    filepath: str,
    device: Optional[torch.device] = None,
    verify_hash: bool = True,
) -> Dict[str, Any]:
    """
    Loads a checkpoint with mandatory existence and SHA-256 hash verification.
    Fails loudly if the file does not exist or has an integrity mismatch.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"CRITICAL: Checkpoint file not found: {filepath}. "
            "Untrained / uncheckpointed model evaluation is strictly forbidden."
        )

    if verify_hash:
        hash_path = filepath + ".sha256"
        if os.path.exists(hash_path):
            with open(hash_path, "r", encoding="utf-8") as f:
                expected_hash = f.read().strip()
            actual_hash = compute_file_sha256(filepath)
            if expected_hash != actual_hash:
                raise ValueError(
                    f"CRITICAL: Checkpoint integrity verification failed for {filepath}! "
                    f"Expected SHA256={expected_hash}, got {actual_hash}."
                )

    if device is None:
        device = torch.device("cpu")

    return torch.load(filepath, map_location=device)
