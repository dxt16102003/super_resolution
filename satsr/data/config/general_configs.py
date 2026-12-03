"""Settings shared by every step: folders, file naming, the paired scenes, sensor grid and the approved mask."""
from pathlib import Path

PROJECT_ROOT = Path("/mnt/d/Test-CV")
DATA_ROOT = PROJECT_ROOT / "data"
RAW_LR_DIR = DATA_ROOT / "raw" / "planet_3m"
RAW_HR_DIR = DATA_ROOT / "raw" / "skysat_0.5m"
TILED_DIR = DATA_ROOT / "interim" / "tiled"
MASKS_DIR = DATA_ROOT / "interim" / "masks_v21"
REGIONS_DIR = DATA_ROOT / "interim" / "regions"
PROCESSED_DIR = DATA_ROOT / "processed"
SHIFTS_DIR = PROCESSED_DIR / "shifts"
GLOBAL_SHIFTS_PATH = SHIFTS_DIR / "global_shifts.json"
FLAG_DECISION_PATH = SHIFTS_DIR / "flag_filter_decision.json"
RADIOMETRY_PATH = PROCESSED_DIR / "radiometry.json"
PATCHES_DIR = PROCESSED_DIR / "patches"
FOLDS_DIR = PROCESSED_DIR / "folds"
HR_HIST_DIR = PROCESSED_DIR / "hr_hist"
RUNS_ROOT = PROJECT_ROOT / "super_resolution" / "runs"
PREPROCESS_RUNS_DIR = RUNS_ROOT / "preprocess"

LR_SUFFIX = "_pss.tif"
HR_SUFFIX = "_skysat.tif"

# Short names (acquisition MMDD) of the scenes that have an HR image, in date order; also the fold order.
PAIRED_SCENES = ("0330", "0727", "0802", "1002")
LR_ONLY_SCENES = 1              # the test scene: LR only, never used for any statistic

BANDS = 4
SCALE = 6
HR_PIXEL_SIZE = 0.5
GRID_TOLERANCE = 1e-6           # metres, for comparing LR / HR / mask grids

# Approved change/cloud mask on the LR grid, produced outside this repo by make_masks.py v2.1.
# Codes: 0 usable, 1 nodata, 2 change, 3 cloud in one image only, 4 buffer ring around changes.
MASK_SUFFIX = "_mask.tif"
MASK_SOURCE_TAG = "make_masks.py v2.1"
MASK_CODES = (0, 1, 2, 3, 4)
MASK_USABLE = 0
MASK_NODATA = 1

SEED = 0

# Offline dataset steps in run order (modules under scripts/); used by scripts/run_dataset_flow.py.
DATASET_FLOW_STEPS = (
    "scripts.convert_to_tiled",
    "scripts.build_regions",
    "scripts.register_patches",
    "scripts.check_flag_filter",
    "scripts.fit_radiometry",
    "scripts.extract_patches",
    "scripts.build_folds",
    "scripts.build_val_tiles",
)
COMPARE_REL_TOL = 1e-9          # scripts/compare_outputs.py: numbers this close count as equal
