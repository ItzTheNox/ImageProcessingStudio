"""Histogram analysis and contrast enhancement implemented from pixel counts."""
import numpy as np
from point_operations import grayscale

def histogram(image):
    gray = grayscale(image)
    counts = np.zeros(256, dtype=np.int64)
    # Count each intensity explicitly
    for value in gray.ravel():
        counts[int(value)] += 1
    return counts

def contrast_stretch(image):
    gray = grayscale(image)
    low, high = int(gray.min()), int(gray.max())
    if high == low:
        return gray.copy()
    out = (gray.astype(np.float32)-low) * (255.0/(high-low))
    return np.clip(out, 0, 255).astype(np.uint8)

def histogram_equalization(image):
    gray = grayscale(image)
    counts = histogram(gray)
    cdf = counts.cumsum()
    nonzero = cdf[cdf > 0]
    if nonzero.size == 0 or cdf[-1] == nonzero[0]:
        return gray.copy()
    cdf_min = nonzero[0]
    lut = np.round((cdf-cdf_min) * 255.0 / (cdf[-1]-cdf_min))
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[gray]
