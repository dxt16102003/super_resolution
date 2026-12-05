"""Scene helpers: short scene name, the paired scenes, fold training scenes and the approved masks."""
from satsr.data.config.general_configs import (HR_SUFFIX, LR_SUFFIX, MASK_SOURCE_TAG, MASK_SUFFIX, MASKS_DIR,
                                               PAIRED_SCENES, TILED_DIR)
from satsr.utils.io.rasters import list_scene_files, read_array, read_tags


def short_name(stem):
    """'port_20250330_062546_...' -> '0330' (MMDD of the acquisition date token)."""
    return stem.split("_")[1][4:8]


def paired_scenes():
    """Tiled scenes that have an HR image, keyed by short name in date order; the LR-only test scene is never
    returned, so no statistic can be computed on it."""
    scenes = list_scene_files(TILED_DIR, TILED_DIR, LR_SUFFIX, HR_SUFFIX)
    return {short_name(s.stem): s for s in scenes if s.hr_path is not None}


def train_scenes(val_scene):
    """Short names of the training scenes when val_scene is held out; None keeps all paired scenes."""
    return [name for name in PAIRED_SCENES if name != val_scene]


def load_mask(path, source_tag):
    """Approved mask (LR grid, uint8 codes); its SOURCE tag must contain source_tag."""
    source = read_tags(path).get("SOURCE", "")
    if source_tag not in source:
        raise ValueError(f"mask {path.name}: SOURCE tag {source!r} does not contain {source_tag!r}")
    return read_array(path)[0]


def scene_mask(scene):
    """Approved mask of a paired scene."""
    return load_mask(MASKS_DIR / (scene.lr_path.stem + MASK_SUFFIX), MASK_SOURCE_TAG)
