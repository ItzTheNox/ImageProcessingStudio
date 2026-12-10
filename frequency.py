"""Educational 2-D DFT/IDFT and frequency masks implemented without FFT libraries.

The direct DFT is O(H^2 W^2), so use small grayscale images (e.g. 32x32 or 64x64).
For practical larger images, a hand-written FFT would be a worthwhile extension.
"""
import numpy as np
from point_operations import grayscale

def dft2(image):
    src = grayscale(image).astype(np.float64)
    h,w = src.shape
    out = np.zeros((h,w), dtype=np.complex128)
    for u in range(h):
        for v in range(w):
            total = 0j
            for y in range(h):
                for x in range(w):
                    angle = -2j*np.pi*((u*y/h)+(v*x/w))
                    total += src[y,x] * np.exp(angle)
            out[u,v] = total
    return out

def idft2(spectrum):
    h,w = spectrum.shape
    out = np.zeros((h,w), dtype=np.complex128)
    for y in range(h):
        for x in range(w):
            total = 0j
            for u in range(h):
                for v in range(w):
                    angle = 2j*np.pi*((u*y/h)+(v*x/w))
                    total += spectrum[u,v] * np.exp(angle)
            out[y,x] = total/(h*w)
    return np.clip(np.real(out),0,255).astype(np.uint8)

def magnitude_spectrum(spectrum):
    shifted = np.fft.fftshift(spectrum)  # display-only centering of the manually computed DFT
    return np.log1p(np.abs(shifted))

def frequency_filter(image, cutoff=10, kind="low"):
    spectrum = dft2(image)
    h,w = spectrum.shape
    cy,cx = h//2,w//2
    yy,xx = np.ogrid[:h,:w]
    # Build centered circular mask; move spectrum center for filtering
    shifted = np.fft.fftshift(spectrum)
    distance = np.sqrt((yy-cy)**2+(xx-cx)**2)
    mask = distance <= float(cutoff)
    if kind == "high":
        mask = ~mask
    filtered = shifted * mask
    unshifted = np.fft.ifftshift(filtered)
    return idft2(unshifted)
