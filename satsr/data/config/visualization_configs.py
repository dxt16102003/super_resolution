"""Settings of the comparison crops: HR windows of the val scene on a fixed grid, chosen by declared rules."""
from satsr.data.config.general_configs import PROJECT_ROOT

SAMPLES_DIR = PROJECT_ROOT / "super_resolution" / "outputs" / "samples"
CROP_HR = 256                   # 128 m, about 43 x 43 LR px
CROP_MIN_USABLE = 0.99          # "unchanged" window: share of mask code 0 & HR valid pixels
CROP_MIN_CLASS = 0.9            # land or water window: share of its region class
STRETCH_PERCENTILES = (2, 98)   # per band, on the four panels of a row together, applied to all four
PANEL_GAP_PX = 8
RGB_BANDS = (3, 2, 1)           # user-declared band order, band names unconfirmed
