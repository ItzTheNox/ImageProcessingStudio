# Image Processing Studio - DSP Project

## Requirements
- Python 3.10+ (recommended: Python 3.12 or 3.13)
- NumPy
- Pillow
- Tkinter (normally included with standard Windows Python)

Install:
```bash
python -m pip install numpy pillow
```
Matplotlib is optional for this GUI version; histograms are computed by `histogram.py` and can be plotted separately.

## Run
```bash
python main.py
```

## Team ownership
- Member 1: `point_operations.py`
- Member 2: `spatial_filters.py`
- Member 3: `histogram.py`
- Member 4: `frequency.py`
- Member 5: `geometric.py`
- Team leader: `main.py`, integration, tests, documentation

## Important academic note
The required image operations are implemented with explicit loops/formulas. NumPy is used for arrays, arithmetic, and storage; Pillow is used only to load/save/display images. The 2-D DFT is a direct educational implementation and is intentionally slow: test it on small grayscale images (32x32 or 64x64). Do not claim real-time performance.

## Current limitations to discuss honestly
- Spatial filters return grayscale images for clarity and simpler implementation.
- The direct DFT is computationally expensive.
- The GUI uses one numeric parameter field; for translation it applies the same value to x and y.
- Test each module independently and validate outputs before the final demo.
