import numpy as np

# --- Reference object settings ---
# This is the object you'll hold up to the camera to calibrate real-world size.
# Example default: a red object with a known real-world width in cm.
REFERENCE_WIDTH_CM = 8.56  # e.g. width of a standard credit card
REFERENCE_COLOR_LOWER = np.array([0, 120, 70])    # HSV lower bound (red)
REFERENCE_COLOR_UPPER = np.array([10, 255, 255])  # HSV upper bound (red)

# --- Target object color to measure ---
# Change this to whatever color object you want to detect + size.
TARGET_COLOR_LOWER = np.array([40, 70, 70])    # HSV lower bound (green, example)
TARGET_COLOR_UPPER = np.array([80, 255, 255])  # HSV upper bound (green, example)

# --- Detection tuning ---
MIN_CONTOUR_AREA = 500  # ignore small color blobs (noise)