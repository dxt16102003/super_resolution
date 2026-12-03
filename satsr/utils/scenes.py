"""Scene helpers: cut the short scene name from a file stem, list the paired scenes, split folds, load masks."""
import numpy as np

from satsr.data.config.general_configs import (HR_SUFFIX, LR_SUFFIX, MASK_CODES, MASK_SOURCE_TAG, MASK_SUFFIX,
                                               MASKS_DIR, PAIRED_SCENES, TILED_DIR)
from satsr.utils.io.rasters import list_scene_files, read_array, read_tags


def short_name(stem):
    """'port_20250330_062546_...' -> '0330' (MMDD of the acquisition date token)."""
    return stem.split("_")[1][4:8]


def paired_scenes():
    """Tiled scenes that have an HR image, keyed by short name in date order. The LR-only test scene is never
    returned, so no statistic can be computed on it."""
    scenes = list_scene_files(TILED_DIR, TILED_DIR, LR_SUFFIX, HR_SUFFIX)
    pairs = {short_name(s.stem): s for s in scenes if s.hr_path is not None}
    if tuple(pairs) != PAIRED_SCENES:
        raise ValueError(f"paired scenes {list(pairs)} do not match {PAIRED_SCENES}")
    return pairs


def train_scenes(val_scene):
    """Short names of the training scenes when val_scene is held out; None keeps all paired scenes."""
    return [name for name in PAIRED_SCENES if name != val_scene]


def load_mask(path, source_tag, codes):
    """Read an approved mask (1 band uint8 on the LR grid); raise unless its SOURCE tag and codes match."""
    source = read_tags(path).get("SOURCE", "")
    if source_tag not in source:
        raise ValueError(f"mask {path.name}: SOURCE tag {source!r} does not contain {source_tag!r}")
    data = read_array(path)
    if data.shape[0] != 1 or data.dtype != np.uint8:
        raise ValueError(f"mask {path.name}: expected 1 band uint8, got {data.shape[0]} bands {data.dtype}")
    mask = data[0]
    unexpected = np.setdiff1d(np.unique(mask), codes)
    if unexpected.size:
        raise ValueError(f"mask {path.name}: unexpected codes {unexpected.tolist()}")
    return mask


def scene_mask(scene):
    """Approved mask of a paired scene."""
    return load_mask(MASKS_DIR / (scene.lr_path.stem + MASK_SUFFIX), MASK_SOURCE_TAG, MASK_CODES)
