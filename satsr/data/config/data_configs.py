"""Settings of the patch index, sampling classes, fold normalization and fixed validation tiles."""

# Training patches: LR 64 x 64 on a stride-32 grid, kept if at least half of the pixels are usable (code 0).
PATCH_LR = 64
PATCH_STRIDE = 32
PATCH_MIN_USABLE = 0.5

# Patch class from its water share on the region map: water > 0.9, land < 0.1, otherwise mixed.
REGION_WATER_PATCH = 0.9
REGION_LAND_PATCH = 0.1

# Per-band scale s_b = this percentile of usable LR pixels of the fold's training scenes.
NORM_PERCENTILE = 99.5

# Fixed validation tiles: whole LR blocks aligned to the LR origin with enough usable pixels, evenly picked.
VAL_TILE_LR = 256
VAL_TILE_MIN_USABLE = 0.5
VAL_TILE_MAX = 16

AUG_MODES = 8                   # flips/rotations of the square used by training augmentation
