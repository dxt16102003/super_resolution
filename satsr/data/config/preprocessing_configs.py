"""Settings of the offline preprocessing steps: tiling, region map, registration, flag filter, radiometry fit."""

# Tiled copies of the raw GeoTIFFs; pixel values and georeferencing stay unchanged.
TILE_BLOCK_SIZE = 512
TILE_COMPRESS = "ZSTD"
TILE_PREDICTOR = 2

# Region map of each scene from its own LR image. Water = Otsu threshold on band 4 (NIR-like), then a square
# opening + closing; if the split is weak (eta too low or water share outside the range) a texture rule is used.
INVALID, WATER, LAND, SHIP = 0, 1, 2, 3
NIR_BAND_INDEX = 3
REGION_MORPH_SIZE = 3
REGION_MIN_ETA = 0.5
REGION_WATER_RANGE = (0.05, 0.95)
REGION_SHIP_AREA = (3, 500)     # LR px; bright blobs fully inside water
REGION_TEXTURE_WINDOW = 5
REGION_TEXTURE_EPS = 1e-3

# Registration: one global shift per scene is applied to every patch. Each patch also gets its own phase
# correlation estimate, used only to flag patches whose reliable estimate disagrees with the global shift.
REG_GLOBAL_MAX_CROP = 4096      # side of the central crop for the global estimate (LR px)
REG_GLOBAL_MAX_SHIFT = 15       # global search radius (LR px)
REG_WINDOW = 128                # context window centred on each patch (LR px)
REG_MAX_SHIFT = 7               # per-patch search radius (LR px)
REG_UPSAMPLE = 20               # sub-pixel refinement step = 1/20 LR px
REG_PSR_EXCLUDE_HALF = 5        # PSR ignores the 11 x 11 box around the peak
REG_MIN_PSR = 15.0              # a patch estimate is reliable from this PSR
REG_MAX_PATCH_GLOBAL_DIST = 1.0  # flag: reliable and |patch - global| > 1 LR px (Euclidean)
REG_RESIDUAL_LIMIT_HR = 3.0     # logged share of reliable patches off by more than the loss tolerance (HR px)

# Flag filter rule. On land/mixed patches compare the median usable (code 0) fraction of flagged vs not
# flagged patches. If flagged patches are lower by >= FLAG_RULE_MIN_GAP in at least FLAG_RULE_MIN_SCENES
# scenes, the flags mostly follow masked change, so they are not used; otherwise flagged patches are dropped
# in every scene.
FLAG_RULE_MIN_GAP = 0.10
FLAG_RULE_MIN_SCENES = 3
FLAG_RULE_CODES = (0, 2, 4)     # mask codes whose patch fractions are recorded with the decision

# Radiometry: per-scene, per-band robust line HR_down = a * LR + b on usable pixels (Theil-Sen). The sample takes
# the same number of water and non-water pixels (scene region map; ships count as non-water), at most this many each.
FIT_SAMPLES_PER_CLASS = 200_000
FIT_PAIRS = 200_000
FIT_TRIM = (5, 95)
