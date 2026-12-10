"""Geometric transforms use inverse mapping and hand-written interpolation."""
import math
import numpy as np

def _sample_nearest(src, x, y):
    h,w = src.shape[:2]
    xi, yi = int(round(x)), int(round(y))
    if 0 <= xi < w and 0 <= yi < h:
        return src[yi, xi]
    return 0 if src.ndim == 2 else np.zeros(src.shape[2], dtype=np.uint8)

def _sample_bilinear(src, x, y):
    h,w = src.shape[:2]
    if x < 0 or y < 0 or x > w-1 or y > h-1:
        return 0 if src.ndim == 2 else np.zeros(src.shape[2], dtype=np.float32)
    x0,y0 = int(math.floor(x)), int(math.floor(y))
    x1,y1 = min(x0+1,w-1), min(y0+1,h-1)
    dx,dy = x-x0,y-y0
    return ((1-dx)*(1-dy)*src[y0,x0] + dx*(1-dy)*src[y0,x1] +
            (1-dx)*dy*src[y1,x0] + dx*dy*src[y1,x1])

def resize(image, scale=1.5, method="bilinear"):
    scale = float(scale)
    if scale <= 0: raise ValueError("Scale must be greater than zero.")
    h,w = image.shape[:2]
    nh,nw = max(1,int(round(h*scale))), max(1,int(round(w*scale)))
    out_shape = (nh,nw) if image.ndim == 2 else (nh,nw,image.shape[2])
    out = np.zeros(out_shape, dtype=np.float32)
    sampler = _sample_nearest if method == "nearest" else _sample_bilinear
    for y in range(nh):
        for x in range(nw):
            sx = x / scale
            sy = y / scale
            out[y,x] = sampler(image, sx, sy)
    return np.clip(out,0,255).astype(np.uint8)

def translate(image, dx=30, dy=20):
    h,w = image.shape[:2]
    shape = (h,w) if image.ndim == 2 else (h,w,image.shape[2])
    out = np.zeros(shape, dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            sx,sy = x-int(dx), y-int(dy)
            if 0 <= sx < w and 0 <= sy < h:
                out[y,x] = image[sy,sx]
    return out

def rotate(image, angle=30, method="bilinear"):
    h,w = image.shape[:2]
    rad = math.radians(float(angle))
    c,s = math.cos(rad), math.sin(rad)
    # Expand canvas so the rotated image is not clipped
    nh = max(1, int(abs(h*c)+abs(w*s)))
    nw = max(1, int(abs(w*c)+abs(h*s)))
    shape = (nh,nw) if image.ndim == 2 else (nh,nw,image.shape[2])
    out = np.zeros(shape, dtype=np.float32)
    src_cx,src_cy = (w-1)/2,(h-1)/2
    dst_cx,dst_cy = (nw-1)/2,(nh-1)/2
    sampler = _sample_nearest if method == "nearest" else _sample_bilinear
    for y in range(nh):
        for x in range(nw):
            xd,yd = x-dst_cx, y-dst_cy
            sx = c*xd + s*yd + src_cx
            sy = -s*xd + c*yd + src_cy
            out[y,x] = sampler(image,sx,sy)
    return np.clip(out,0,255).astype(np.uint8)
