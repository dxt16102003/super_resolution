"""Colours of the review images (region overlay and patch flag map)."""
import numpy as np

WATER_TINT = np.array([0.1, 0.3, 1.0])
SHIP_COLOR = np.array([1.0, 0.0, 0.0])
FLAG_COLORS = {"psr_low": (90, 90, 90), "agree": (60, 170, 60), "drop": (220, 30, 30)}
FLAG_MAP_CELL_PX = 4            # each patch cell is drawn as a 4 x 4 block
