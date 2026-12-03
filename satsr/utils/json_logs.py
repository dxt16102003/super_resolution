"""JSON read/write and timestamped run folders."""
import json
from datetime import datetime


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, data):
    """Indented JSON; creates the parent folder; numpy arrays and scalars are written as lists / numbers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def new_run_dir(parent, prefix=""):
    """parent / <prefix><YYYYmmdd_HHMMSS>; created by the first write into it."""
    return parent / (prefix + datetime.now().strftime("%Y%m%d_%H%M%S"))
