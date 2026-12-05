"""Settings of tiled inference and of the validation metrics."""
from satsr.data.config.general_configs import PROJECT_ROOT, RUNS_ROOT

EVAL_RUNS_DIR = RUNS_ROOT / "bicubic_baseline"

# Tiled inference: LR tiles of 128 px sharing 16 px with each neighbour, blended with linear ramps.
INFER_TILE_LR = 128
INFER_OVERLAP_LR = 16
# Low-frequency splice of each network tile with its bicubic: Gaussian sigma in LR px = largest extra blur of LR
# against area-averaged HR over the training scenes (0727, 0802, 1002).
LFA_SIGMA_LR = 2.5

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

# HR is compared at +D (the val scene's integer global shift, main result) and at 0; one sign for all scenes.
SHIFT_SIGN = 1
SHIFT_KEYS = ("plus", "zero")

METRICS_CSV_FIELDS = ("run_id", "exp", "fold", "val_scene", "method", "g", "shifted", "metric", "band", "value",
                      "domain", "mask", "R_b", "n_pixels", "dx_lr", "dy_lr", "Dx_hr", "Dy_hr", "shift_sign", "note",
                      "bootstrap_blocks")
CPSNR_WARNING = "bicubic cPSNR: shift surface nearly flat (bicubic is blurry); (u, v) is not a position estimate"
SCENE_NOTES = {"0727": "shift varies with position (registration); bicubic PSNR-bc peaks near +0.28 D"}

# Trained-model evaluation: its runs, and the "SR beats bicubic" rule against a bicubic run on the same blocks and
# mask (delta PSNR-bc at least this many dB and a bootstrap CI lower bound above 0).
SR_EVAL_RUNS_DIR = RUNS_ROOT / "sr_eval"
C_SR_MIN_DELTA = 0.1

# run.py: weights used without --weights; the submitted SR is the native output copied onto this CRS by cubic
# resampling on a pixel-aligned grid, in blocks of this many output px read with this many source px of margin.
RUN_WEIGHTS_PATH = PROJECT_ROOT / "super_resolution" / "weights" / "swinir-m_x6_v1_06-12.pth"
SUBMIT_CRS = "EPSG:32649"
REPROJECT_BLOCK = 2048
REPROJECT_MARGIN = 8
