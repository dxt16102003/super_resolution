"""Provenance of a run: file checksums and the state of the code folder."""
import hashlib
import subprocess
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state():
    """Commit of the code folder (super_resolution) and whether it has uncommitted changes."""
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True).stdout.strip()

    return {"git_hash": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain"))}
