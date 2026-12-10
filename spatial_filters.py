"""Spatial filters implemented with explicit neighborhood loops."""
import numpy as np
from point_operations import grayscale

def _convolve_gray(image, kernel):
    src = grayscale(image).astype(np.float32)
    k = np.asarray(kernel, dtype=np.float32)
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(src, ((ph, ph), (pw, pw)), mode="edge")
    out = np.zeros_like(src)
    # Correlation-style kernel application. For symmetric blur kernels this equals convolution.
    for y in range(src.shape[0]):
        for x in range(src.shape[1]):
            out[y, x] = np.sum(padded[y:y+kh, x:x+kw] * k)
    return np.clip(out, 0, 255).astype(np.uint8)

def mean_blur(image, size=3):
    size = max(1, int(size))
    if size % 2 == 0: size += 1
    return _convolve_gray(image, np.ones((size, size), dtype=np.float32)/(size*size))

def gaussian_blur(image, size=3, sigma=1.0):
    size = max(3, int(size))
    if size % 2 == 0: size += 1
    sigma = max(float(sigma), 1e-6)
    r = size // 2
    yy, xx = np.mgrid[-r:r+1, -r:r+1]
    kernel = np.exp(-(xx*xx + yy*yy)/(2*sigma*sigma))
    kernel /= kernel.sum()
    return _convolve_gray(image, kernel)

def median_filter(image, size=3):
    src = grayscale(image)
    size = max(1, int(size))
    if size % 2 == 0: size += 1
    p = size // 2
    padded = np.pad(src, ((p,p),(p,p)), mode="edge")
    out = np.zeros_like(src)
    for y in range(src.shape[0]):
        for x in range(src.shape[1]):
            out[y,x] = np.median(padded[y:y+size, x:x+size])
    return out

def sharpen(image):
    kernel = [[0,-1,0],[-1,5,-1],[0,-1,0]]
    return _convolve_gray(image, kernel)

def edge_detect(image):
    gx = _convolve_gray(image, [[-1,0,1],[-2,0,2],[-1,0,1]]).astype(np.float32)
    gy = _convolve_gray(image, [[-1,-2,-1],[0,0,0],[1,2,1]]).astype(np.float32)
    return np.clip(np.sqrt(gx*gx + gy*gy), 0, 255).astype(np.uint8)

def emboss(image):
    return _convolve_gray(image, [[-2,-1,0],[-1,1,1],[0,1,2]])
