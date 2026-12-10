"""Point operations: each output pixel depends only on the corresponding input pixel."""
import numpy as np

def _clip_uint8(a):
    return np.clip(a, 0, 255).astype(np.uint8)

def brightness(image, value=30):
    return _clip_uint8(image.astype(np.int16) + int(value))

def contrast(image, factor=1.25):
    # factor=1 leaves image unchanged; values above 1 increase contrast
    return _clip_uint8((image.astype(np.float32) - 127.5) * float(factor) + 127.5)

def negative(image):
    return (255 - image).astype(np.uint8)

def grayscale(image):
    if image.ndim == 2:
        return image.copy()
    # Standard weighted RGB luminance approximation
    gray = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    return _clip_uint8(gray)

def gamma_correction(image, gamma=1.0):
    gamma = float(gamma)
    if gamma <= 0:
        raise ValueError("Gamma must be greater than zero.")
    normalized = image.astype(np.float32) / 255.0
    return _clip_uint8((normalized ** gamma) * 255.0)

def threshold(image, level=128):
    gray = grayscale(image)
    return np.where(gray >= int(level), 255, 0).astype(np.uint8)
