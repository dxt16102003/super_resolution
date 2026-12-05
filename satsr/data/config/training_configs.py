"""Settings of the SwinIR models and their training."""
from satsr.data.config.general_configs import PROJECT_ROOT

# Released SwinIR-M classical x3 checkpoint (DF2K, LR patch 64, window 8); the main model starts from it.
PRETRAINED_X3_PATH = (PROJECT_ROOT / "SwinIR" / "model_zoo" / "swinir"
                      / "001_classicalSR_DF2K_s64w8_SwinIR-M_x3.pth")
PRETRAINED_X3_SHA256 = "6eca3aee41f53322cd2f5a13650e212b80be8f3c0439d6fe19aef13ab1f509c7"

# SwinIR constructor arguments without upscale (set by the builders). use_checkpoint (gradient checkpointing) is
# a default only: the training entrypoint may switch it on when memory runs out.
M1_ARCH = {"in_chans": 4, "img_size": 64, "window_size": 8, "img_range": 1.0, "depths": [6] * 6, "embed_dim": 180,
           "num_heads": [6] * 6, "mlp_ratio": 2, "upsampler": "pixelshuffle", "resi_connection": "1conv",
           "drop_path_rate": 0.1, "use_checkpoint": False}
M2_ARCH = {"in_chans": 4, "img_size": 64, "window_size": 8, "img_range": 1.0, "depths": [6] * 4, "embed_dim": 60,
           "num_heads": [6] * 4, "mlp_ratio": 2, "upsampler": "pixelshuffledirect", "resi_connection": "1conv",
           "drop_path_rate": 0.1, "use_checkpoint": False}

# New x2 conv of the main model's head: Kaiming normal times this scale, bias 0.
NEW_CONV_INIT_SCALE = 0.1

# The training loss searches HR shifts of +-this many HR px; training HR windows carry this halo on each side.
# Separate from the metric's cPSNR search range on purpose.
LOSS_SHIFT_MAX_HR = 3
# A shift competes in the loss only if its mask covers at least this share of the 384 x 384 SR pixels; a sample
# with no such shift is dropped from the batch mean.
LOSS_MIN_MASK_FRACTION = 0.1
# A sample keeps the zero shift when its loss there is at most this share above its minimum over the shifts.
LOSS_ZERO_SHIFT_MARGIN = 0.05

# Training schedule. Steps are optimizer steps; the effective batch stays fixed when memory forces smaller
# micro-batches with gradient accumulation.
M1_ITERS = 50_000
M2_ITERS = 100_000
M1_BATCH = 8
M2_BATCH = 16
ITERS_PER_EPOCH = 500           # pseudo-epoch: the weighted sampler draws this many steps of patches at a time
FREEZE_ITERS = 5000             # main model: body frozen for the first steps, only the new layers train
M1_NEW_PREFIXES = ("conv_first.", "upsample.2.", "conv_last.")
LR_NEW = 2e-4                   # new layers of the main model; every layer of the small model
LR_BODY = 5e-5
ADAM_BETAS = (0.9, 0.99)
EMA_DECAY = 0.999
AUTOCAST_DTYPE = "bfloat16"     # forward on GPU; loss, moving average and metrics stay float32

# Logging, monitoring validation (never used to pick a checkpoint) and resume checkpoints.
LOG_EVERY = 200
VAL_EVERY = 2500
CKPT_EVERY = 5000               # multiple of ITERS_PER_EPOCH
CKPT_KEEP = 20
VAL_TILE_BATCH = 4              # LR tiles per forward during validation
NUM_WORKERS = 4

# Network names stored in checkpoints.
M1_NAME = "swinir_m_x6"
M2_NAME = "swinir_s_x6"
MODELS = {"m1": (M1_NAME, M1_ARCH, M1_BATCH, M1_ITERS), "m2": (M2_NAME, M2_ARCH, M2_BATCH, M2_ITERS)}

# Files of a run folder.
BODY_GROUP = "body"             # optimizer group of the pretrained body (frozen first)
SNAPSHOT_FILE = "config_snapshot.json"
TRAIN_LOG = "train_log.csv"
VAL_LOG = "val_log.csv"
OPTIM_SUFFIX = "_optim.pth"
