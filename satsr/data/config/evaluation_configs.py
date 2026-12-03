"""Settings of tiled inference and of the validation metrics."""
from satsr.data.config.general_configs import RUNS_ROOT

EVAL_RUNS_DIR = RUNS_ROOT / "bicubic_baseline"

# Tiled inference: LR tiles of 128 px sharing 16 px with each neighbour, blended with linear ramps.
INFER_TILE_LR = 128
INFER_OVERLAP_LR = 16

# Metrics are accumulated over LR-aligned blocks (also the bootstrap unit); each block is read with a halo so
# windowed metrics (SSIM, shifted cPSNR) see real neighbours at the block edge.
EVAL_BLOCK_LR = 256
EVAL_HALO_HR = 8
CPSNR_MAX_SHIFT = 3             # cPSNR searches +-3 HR px
SSIM_RADIUS = 5
R_PERCENTILE = 99.9             # data range R_b = this percentile of valid HR pixels of the training scenes
HR_HIST_BINS = 65536
ERGAS_RATIO = 0.5 / 3
BOOT_ITERATIONS = 1000
BOOT_MIN_FRACTION = 0.1         # blocks with fewer masked pixels than this share are not bootstrap units

# HR is compared at +D (the val scene's integer global shift), 0 and -D. One sign for all scenes; set -1 only
# if, for bicubic with g identity, PSNR-bc at -D beats +D in most of the 4 scenes ("minus_beats_plus" in log).
SHIFT_SIGN = 1
SHIFT_KEYS = ("plus", "zero", "minus")

METRICS_CSV_FIELDS = ("run_id", "exp", "fold", "val_scene", "method", "g", "shifted", "metric", "band", "value",
                      "domain", "mask", "R_b", "n_pixels", "dx_lr", "dy_lr", "Dx_hr", "Dy_hr", "shift_sign",
                      "sign_check_ok", "note", "bootstrap_blocks")
CPSNR_WARNING ="bicubic cPSNR: shift surface nearly flat (bicubic is blurry); (u, v) is not a position estimate"
SCENE_NOTES = {"0727": "shift varies with position (registration); bicubic PSNR-bc peaks near +0.28 D"}
