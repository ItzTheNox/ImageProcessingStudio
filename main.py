"""Image Processing Studio - Tkinter interface connecting the five DSP modules."""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np

import point_operations as point
import spatial_filters as spatial
import histogram as hist
import frequency
import geometric

class ImageStudio:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Processing Studio - DSP Project")
        self.root.geometry("1100x720")
        self.original = None
        self.current = None
        self.original_photo = None
        self.result_photo = None
        self._build_ui()

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")
        ttk.Button(top, text="Open Image", command=self.open_image).pack(side="left", padx=4)
        ttk.Button(top, text="Reset", command=self.reset).pack(side="left", padx=4)
        ttk.Button(top, text="Save Result", command=self.save_image).pack(side="left", padx=4)

        controls = ttk.LabelFrame(self.root, text="DSP Operations", padding=10)
        controls.pack(fill="x", padx=10, pady=5)

        self.operation = tk.StringVar(value="Brightness")
        choices = [
            "Brightness","Contrast","Negative","Grayscale","Gamma","Threshold",
            "Mean Blur","Gaussian Blur","Median Filter","Sharpen","Edge Detection","Emboss",
            "Histogram Equalization","Contrast Stretching","DFT Spectrum","Low-pass Filter","High-pass Filter",
            "Rotate","Resize","Translate"
        ]
        ttk.Label(controls, text="Operation:").grid(row=0,column=0,sticky="w")
        ttk.Combobox(controls, textvariable=self.operation, values=choices, state="readonly", width=25).grid(row=0,column=1,padx=5)
        ttk.Label(controls, text="Parameter:").grid(row=0,column=2,padx=(15,2))
        self.param = tk.StringVar(value="30")
        ttk.Entry(controls, textvariable=self.param, width=10).grid(row=0,column=3,padx=5)
        ttk.Button(controls, text="Apply", command=self.apply).grid(row=0,column=4,padx=10)
        ttk.Label(controls, text="Examples: brightness=30, gamma=1.2, threshold=128, angle=30, scale=1.5, cutoff=10").grid(row=1,column=0,columnspan=5,sticky="w",pady=8)

        panels = ttk.Frame(self.root, padding=10)
        panels.pack(fill="both", expand=True)
        left = ttk.LabelFrame(panels, text="Original", padding=5)
        right = ttk.LabelFrame(panels, text="Processed result", padding=5)
        left.pack(side="left", fill="both", expand=True, padx=5)
        right.pack(side="left", fill="both", expand=True, padx=5)
        self.original_label = ttk.Label(left, text="Open an image to begin")
        self.result_label = ttk.Label(right, text="Your result will appear here")
        self.original_label.pack(expand=True)
        self.result_label.pack(expand=True)
        self.status = tk.StringVar(value="Ready. Open a PNG, JPEG, or BMP image.")
        ttk.Label(self.root, textvariable=self.status, relief="sunken", anchor="w").pack(fill="x", side="bottom")

    def _display(self, array, label_name):
        image = Image.fromarray(array)
        image.thumbnail((500,500))
        photo = ImageTk.PhotoImage(image)
        if label_name == "original":
            self.original_photo = photo
            self.original_label.configure(image=photo, text="")
        else:
            self.result_photo = photo
            self.result_label.configure(image=photo, text="")

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images","*.png *.jpg *.jpeg *.bmp")])
        if not path: return
        try:
            img = Image.open(path).convert("RGB")
            self.original = np.array(img, dtype=np.uint8)
            self.current = self.original.copy()
            self._display(self.original, "original")
            self._display(self.current, "result")
            self.status.set(f"Loaded {path}")
        except Exception as exc:
            messagebox.showerror("Open image error", str(exc))

    def reset(self):
        if self.original is None: return
        self.current = self.original.copy()
        self._display(self.current, "result")
        self.status.set("Result reset to original image.")

    def save_image(self):   
        if self.current is None:
            messagebox.showinfo("No image", "Open an image first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG","*.png"),("JPEG","*.jpg"),("BMP","*.bmp")])
        if not path: return
        Image.fromarray(self.current).save(path)
        self.status.set(f"Saved {path}")

    def apply(self):
        if self.current is None:
            messagebox.showinfo("No image", "Open an image first.")
            return
        op = self.operation.get()
        try:
            p = float(self.param.get())
            img = self.current
            if op == "Brightness": result = point.brightness(img, int(p))
            elif op == "Contrast": result = point.contrast(img, p)
            elif op == "Negative": result = point.negative(img)
            elif op == "Grayscale": result = point.grayscale(img)
            elif op == "Gamma": result = point.gamma_correction(img, p)
            elif op == "Threshold": result = point.threshold(img, int(p))
            elif op == "Mean Blur": result = spatial.mean_blur(img, int(p))
            elif op == "Gaussian Blur": result = spatial.gaussian_blur(img, int(p), 1.0)
            elif op == "Median Filter": result = spatial.median_filter(img, int(p))
            elif op == "Sharpen": result = spatial.sharpen(img)
            elif op == "Edge Detection": result = spatial.edge_detect(img)
            elif op == "Emboss": result = spatial.emboss(img)
            elif op == "Histogram Equalization": result = hist.histogram_equalization(img)
            elif op == "Contrast Stretching": result = hist.contrast_stretch(img)
            elif op == "DFT Spectrum":
                spec = frequency.dft2(img)
                spectrum = frequency.magnitude_spectrum(spec)
                result = np.uint8(255*spectrum/(spectrum.max() or 1))
            elif op == "Low-pass Filter": result = frequency.frequency_filter(img, p, "low")
            elif op == "High-pass Filter": result = frequency.frequency_filter(img, p, "high")
            elif op == "Rotate": result = geometric.rotate(img, p)
            elif op == "Resize": result = geometric.resize(img, p)
            elif op == "Translate": result = geometric.translate(img, int(p), int(p))
            else: return
            self.current = np.asarray(result, dtype=np.uint8)
            self._display(self.current, "result")
            self.status.set(f"Applied: {op}. You can apply another operation or save.")
        except Exception as exc:
            messagebox.showerror("Processing error", str(exc))

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageStudio(root)
    root.mainloop()
