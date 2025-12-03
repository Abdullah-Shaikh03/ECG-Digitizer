#!/usr/bin/env python3
"""
ecg_digitizer_v2.py

Improved ECG image -> time-series pipeline:
 - robust binary mask generation (adaptive threshold + grid suppression)
 - lead segmentation (split multi-lead image into horizontal bands)
 - skeletonization and small-object removal
 - column-wise median extraction, interpolation, smoothing, resampling
 - visualization (overlay), exports (CSV / numpy / WFDB optional)
"""

import os
import sys
import math
import glob
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend for saving images
import matplotlib.pyplot as plt
# Optional libraries - handle imports gracefully
try:
    import cv2
except Exception as e:
    raise ImportError(
        "OpenCV (cv2) is required. Install with `pip install opencv-python`") from e

try:
    from skimage.morphology import skeletonize, remove_small_objects
    from skimage.filters import threshold_otsu
except Exception as e:
    raise ImportError(
        "scikit-image is required. Install with `pip install scikit-image`") from e

try:
    from scipy.signal import savgol_filter
except Exception:
    # savgol is in scipy
    raise ImportError("scipy is required. Install with `pip install scipy`")


# ---------------------------
# Preprocessing Utilities
# ---------------------------
def adaptive_threshold_gray(gray: np.ndarray, blocksize: int = 51, C: int = 9, invert: bool = True) -> np.ndarray:
    """
    Compute adaptive threshold on a grayscale image.
    Returns binary image (0/255).
    """
    if blocksize % 2 == 0:
        blocksize += 1
    # clamp blocksize to image width/height
    blocksize = max(3, min(blocksize, min(gray.shape) - 1))
    binary = cv2.adaptiveThreshold(
        gray,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY if not invert else cv2.THRESH_BINARY_INV,
        blockSize=blocksize,
        C=C
    )
    return binary


def remove_gridlines(binary_inv: np.ndarray, horiz_len: int = 25, vert_len: int = 25) -> np.ndarray:
    """
    Remove gridlines by morphological opening of long horizontal/vertical structures.
    Input: binary_inv - inverted binary (trace is 1, background 0) or 255/0 with trace==255
    Returns cleaned_inverted with grid components suppressed.
    """
    # Ensure 0/255
    bin_img = (binary_inv > 0).astype(np.uint8) * 255
    # Detect vertical lines
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len))
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
    # Opening will leave long straight lines
    v_lines = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, kernel_v)
    h_lines = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, kernel_h)
    grid = cv2.bitwise_or(v_lines, h_lines)
    # Subtract grid lines
    cleaned = cv2.bitwise_and(bin_img, cv2.bitwise_not(grid))
    return cleaned


def preprocess_mask_rgb(rgb_np: np.ndarray, adapt_blocksize: int = 51, adapt_C: int = 9,
                        remove_grid: bool = True, grid_h=25, grid_v=25, min_object_size: int = 50) -> np.ndarray:
    """
    Convert RGB image numpy -> cleaned skeletonized binary mask (0/255).
    Steps:
      - convert to grayscale
      - adaptive threshold (inverted so trace is white)
      - optional gridline detection & removal
      - remove small objects
      - skeletonize to 1-pixel trace
    Returns binary uint8 0/255
    """
    # Convert to gray
    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
    # If background is dark and trace light we want adapt to produce foreground as 255
    invert_choice = True
    # compute binary using adaptive threshold
    bin_adapt = adaptive_threshold_gray(
        gray, blocksize=adapt_blocksize, C=adapt_C, invert=invert_choice)
    # optionally remove gridlines
    if remove_grid:
        cleaned = remove_gridlines(
            bin_adapt, horiz_len=grid_h, vert_len=grid_v)
    else:
        cleaned = bin_adapt
    # Convert to boolean, remove small objects
    bool_mask = (cleaned > 0)
    if bool_mask.sum() == 0:
        # try simple Otsu fallback
        try:
            th = threshold_otsu(gray)
            bool_mask = (gray > th)
        except Exception:
            bool_mask = (cleaned > 0)
    # remove small objects (keeps larger connected components)
    try:
        bool_mask = remove_small_objects(bool_mask, min_size=min_object_size)
    except Exception:
        # fallback: use morphological open if remove_small_objects not available
        kernel = np.ones((3, 3), np.uint8)
        bool_mask = cv2.morphologyEx(
            (bool_mask.astype(np.uint8) * 255), cv2.MORPH_OPEN, kernel).astype(bool)
    # skeletonize
    skel = skeletonize(bool_mask).astype(np.uint8) * 255
    return skel

# ---------------------------
# Lead segmentation utilities
# ---------------------------


def segment_leads(binary_img: np.ndarray, min_band_height: int = 20, min_gap: int = 10) -> List[Tuple[int, int]]:
    """
    Given a binary (0/255) multi-lead ECG image, return list of (start_row, end_row) for each detected lead band.
    Uses vertical projection to find rows with foreground and groups contiguous ranges.
    """
    if binary_img.dtype != np.uint8:
        binary_img = (binary_img > 0).astype(np.uint8) * 255
    # Project along rows (how many foreground pixels per row)
    proj = (binary_img > 0).sum(axis=1)  # shape (H,)
    H = proj.shape[0]
    # consider a row "active" if it has > small threshold (e.g., 0.5% of width)
    threshold_active = max(1, int(binary_img.shape[1] * 0.002))
    active_rows = np.where(proj > threshold_active)[0]
    if active_rows.size == 0:
        return []
    bands = []
    start = active_rows[0]
    prev = active_rows[0]
    for r in active_rows[1:]:
        if r - prev > min_gap:
            # end band
            end = prev
            if (end - start) >= min_band_height:
                # small padding
                bands.append((max(0, start - 2), min(H - 1, end + 2)))
            start = r
        prev = r
    # final band
    end = prev
    if (end - start) >= min_band_height:
        bands.append((max(0, start - 2), min(H - 1, end + 2)))
    return bands

# ---------------------------
# Trace extraction utilities
# ---------------------------


def extract_waveform_from_lead(lead_img: np.ndarray,
                               num_points: int = 1024,
                               invert: bool = False,
                               smooth_window: int = 7) -> np.ndarray:
    """
    Extract 1D waveform from a single-lead binary (0/255) image.
    Steps:
     - column-wise median of foreground y positions on skeleton
     - interpolate NaNs
     - map y -> amplitude [-1,1] (top => +1, bottom => -1)
     - resample to num_points
     - smooth (Savitzky-Golay)
    """
    if lead_img.dtype != np.uint8:
        lead_img = (lead_img > 0).astype(np.uint8) * 255
    h, w = lead_img.shape
    arr = (lead_img > 0).astype(np.uint8)
    if invert:
        arr = 1 - arr
    trace_y = np.full(w, np.nan, dtype=np.float32)
    for x in range(w):
        ys = np.where(arr[:, x] > 0)[0]
        if ys.size > 0:
            trace_y[x] = np.median(ys).astype(np.float32)
    idx = np.arange(w)
    valid = ~np.isnan(trace_y)
    if valid.sum() < 2:
        # fallback: return zeros
        out = np.zeros(num_points, dtype=np.float32)
        return out
    trace_y = np.interp(idx, idx[valid], trace_y[valid])
    # map to amplitude
    amplitude = 1.0 - (trace_y / max(1, (h - 1))) * 2.0
    # resample to num_points
    new_x = np.linspace(0, w - 1, num_points)
    amp_resampled = np.interp(new_x, np.arange(w), amplitude)
    # smoothing
    if smooth_window is not None and smooth_window % 2 == 1 and num_points >= smooth_window:
        try:
            amp_resampled = savgol_filter(amp_resampled, smooth_window, 3)
        except Exception:
            pass
    return amp_resampled.astype(np.float32)

# ---------------------------
# Visual helpers
# ---------------------------


def overlay_trace_on_image(rgb_img: np.ndarray, signal: np.ndarray, band_top: int, band_bottom: int,
                           color=(255, 0, 0), linewidth: int = 1) -> Image.Image:
    """
    Draw signal overlay on RGB image for the band [band_top:band_bottom].
    signal is normalized in [-1,1] with length L.
    Returns PIL Image.
    This implementation is backend-robust and handles various matplotlib canvas methods.
    """
    import matplotlib
    # Create a figure sized to image pixels (so canvas has same resolution)
    H, W, _ = rgb_img.shape
    dpi = 100.0
    # compute figure size in inches so that W,H pixels -> fig size is W/dpi x H/dpi
    fig_w = W / dpi
    fig_h = H / dpi

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(rgb_img)
    ax.axis('off')

    # map normalized signal to pixel y within band
    L = len(signal)
    xs = np.linspace(0, W - 1, L)
    ys = (1 - ((signal + 1) / 2.0)) * (band_bottom - band_top) + band_top
    ax.plot(xs, ys, color=np.array(color) / 255.0, linewidth=linewidth)

    # draw the canvas
    fig.canvas.draw()

    # Try several ways to extract the RGBA buffer reliably across matplotlib versions
    img_arr = None
    try:
        # Preferred: tostring_rgb (some backends)
        buf = fig.canvas.tostring_rgb()
        img_arr = np.frombuffer(buf, dtype=np.uint8)
        w, h = fig.canvas.get_width_height()
        img_arr = img_arr.reshape((h, w, 3))
    except Exception:
        try:
            # Some builds expose tostring_argb (ARGB order)
            buf = fig.canvas.tostring_argb()
            arr = np.frombuffer(buf, dtype=np.uint8)
            w, h = fig.canvas.get_width_height()
            arr = arr.reshape((h, w, 4))
            # ARGB -> RGB
            img_arr = arr[:, :, [1, 2, 3]].copy()
        except Exception:
            try:
                # Some versions provide a renderer with buffer_rgba() (AGG)
                renderer = fig.canvas.get_renderer()
                buf_rgba = renderer.buffer_rgba()
                # buffer_rgba returns an array-like with shape (h, w, 4)
                arr = np.asarray(buf_rgba)
                # Convert RGBA -> RGB (drop alpha)
                img_arr = arr[:, :, :3].copy()
            except Exception as e:
                plt.close(fig)
                raise RuntimeError(f"Failed to extract figure buffer: {e}")

    plt.close(fig)

    # Convert to PIL and return
    if img_arr is None:
        raise RuntimeError("Could not capture figure image from matplotlib canvas.")
    # Ensure uint8 and correct orientation
    if img_arr.dtype != np.uint8:
        img_arr = (img_arr * 255).astype(np.uint8)
    return Image.fromarray(img_arr)

# ---------------------------
# Classes: Analyzer, Extractor, Evaluator, Exporter
# ---------------------------


class ECGDataAnalyzerV2:
    """Data analysis & plotting utilities (v2)"""

    @staticmethod
    def analyze_dataset(csv_path: str) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        print("=" * 60)
        print("Dataset Analysis (v2)")
        print("=" * 60)
        print(f"Total records: {len(df)}")
        if 'fs' in df.columns:
            print("\nSampling frequency distribution:")
            print(df['fs'].value_counts().sort_index())
        if 'sig_len' in df.columns:
            print("\nSignal length distribution:")
            print(df['sig_len'].value_counts().sort_index())
        # Save a simple histogram if fs exists
        if 'fs' in df.columns:
            plt.figure(figsize=(6, 3))
            df['fs'].value_counts().sort_index().plot(kind='bar')
            plt.title('Sampling Frequency Distribution')
            plt.tight_layout()
            plt.savefig('dataset_fs_dist.png', dpi=150)
            plt.close()
            print("Saved dataset_fs_dist.png")
        return df

    @staticmethod
    def visualize_preprocessing(image_path: str, out_path: str = 'preprocessing_v2.png'):
        img = Image.open(image_path).convert('RGB')
        rgb = np.array(img)
        skel = preprocess_mask_rgb(rgb)
        # create comparison grid similar to previous layout
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(img)
        axes[0].set_title('Original RGB')
        axes[1].imshow(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cmap='gray')
        axes[1].set_title('Grayscale')
        axes[2].imshow(skel, cmap='gray')
        axes[2].set_title('Skeletonized Mask (Final)')
        for ax in axes:
            ax.axis('off')
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved preprocessing visualization to {out_path}")


class ECGGroundTruthExtractorV2:
    """Extract ground-truth time-series per lead from ECG images."""

    @staticmethod
    def extract_all_leads_from_image(image_path: str,
                                     num_points: int = 1024,
                                     save_overlays: bool = True,
                                     out_prefix: Optional[str] = None) -> Dict[str, np.ndarray]:
        """
        Main convenience method: given an ECG image path, return dict of lead_index -> waveform
        Also saves overlays if requested.
        """
        img_pil = Image.open(image_path).convert('RGB')
        rgb = np.array(img_pil)
        # Preprocess to skeletonized mask
        skel = preprocess_mask_rgb(rgb)
        # Segment into horizontal bands
        bands = segment_leads(skel)
        results = {}
        if out_prefix is None:
            out_prefix = os.path.splitext(os.path.basename(image_path))[0]
        for idx, (top, bottom) in enumerate(bands):
            lead_img = skel[top:bottom + 1, :]
            if lead_img.sum() == 0:
                continue
            signal = extract_waveform_from_lead(
                lead_img, num_points=num_points)
            lead_name = f'lead_{idx + 1}'
            results[lead_name] = {
                'signal': signal,
                'band': (top, bottom)
            }
            if save_overlays:
                overlay = overlay_trace_on_image(
                    rgb, signal, top, bottom, color=(255, 0, 0), linewidth=1)
                overlay_path = f'{out_prefix}_{lead_name}_overlay.png'
                overlay.save(overlay_path)
                # Also save the cropped binary lead image
                lead_img_pil = Image.fromarray(lead_img).convert('L')
                lead_img_pil.save(f'{out_prefix}_{lead_name}_mask.png')
                print(
                    f"Saved overlay: {overlay_path} and mask: {out_prefix}_{lead_name}_mask.png")
        # if no bands detected, try fallback: treat entire image as single lead
        if len(results) == 0:
            print("No bands detected — falling back to whole-image extraction")
            signal = extract_waveform_from_lead(skel, num_points=num_points)
            results['lead_1'] = {'signal': signal,
                                 'band': (0, skel.shape[0] - 1)}
            overlay = overlay_trace_on_image(
                rgb, signal, 0, skel.shape[0] - 1, color=(255, 0, 0), linewidth=1)
            overlay.save(f'{out_prefix}_lead_1_overlay.png')
        return results

    @staticmethod
    def visualize_extraction(image_path: str, num_points: int = 1024, out_path='signal_extraction_v2.png'):
        res = ECGGroundTruthExtractorV2.extract_all_leads_from_image(
            image_path, num_points=num_points, save_overlays=False)
        # pick first lead for plotting
        first = next(iter(res.values()))
        signal = first['signal']
        # Plot binary + overlay + extracted waveform
        img = Image.open(image_path).convert('RGB')
        rgb = np.array(img)
        skel = preprocess_mask_rgb(rgb)
        top, bottom = first['band']
        fig, axes = plt.subplots(2, 1, figsize=(12, 6))
        axes[0].imshow(skel, cmap='gray', aspect='auto')
        axes[0].plot(np.linspace(0, skel.shape[1] - 1, len(signal)),
                     (1 - ((signal + 1) / 2.0)) * (bottom - top) + top, color='r')
        axes[0].set_title('Binary ECG (skeleton) + Extracted Trace Overlay')
        axes[1].plot(signal, color='r')
        axes[1].set_title('Extracted Time-Series (normalized)')
        for ax in axes:
            ax.set_xlim(0, len(signal))
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved extraction visualization to {out_path}")
        return signal


class ModelEvaluatorV2:
    """Evaluation metrics for time-series reconstruction"""
    @staticmethod
    def prd(gt: np.ndarray, pred: np.ndarray) -> float:
        num = np.sqrt(np.sum((gt - pred) ** 2))
        den = np.sqrt(np.sum(gt ** 2)) + 1e-12
        return 100.0 * (num / den)

    @staticmethod
    def calculate_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
        mse = np.mean((pred - gt) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(pred - gt))
        # correlation (handle constant arrays)
        if np.allclose(gt, gt[0]):
            corr = 0.0
        else:
            corr = np.corrcoef(pred.flatten(), gt.flatten())[0, 1]
        r2 = 1 - (np.sum((gt - pred) ** 2) /
                  (np.sum((gt - np.mean(gt)) ** 2) + 1e-12))
        prd_v = ModelEvaluatorV2.prd(gt, pred)
        return {'MSE': float(mse), 'RMSE': float(rmse), 'MAE': float(mae), 'Correlation': float(corr), 'R2': float(r2), 'PRD(%)': float(prd_v)}


class TimeSeriesExporterV2:
    @staticmethod
    def export_to_csv(signal: np.ndarray, output_path: str, fs: Optional[int] = None):
        n = len(signal)
        if fs is None:
            time = np.arange(n)
        else:
            time = np.arange(n) / float(fs)
        df = pd.DataFrame({'time': time, 'amplitude': signal})
        df.to_csv(output_path, index=False)
        print(f"Exported CSV to {output_path}")

    @staticmethod
    def export_to_numpy(signal: np.ndarray, output_path: str, fs: Optional[int] = None):
        if fs is None:
            fs = -1
        np.savez(output_path, amplitude=signal, fs=fs)
        print(f"Exported NumPy .npz to {output_path}")

    @staticmethod
    def export_to_wfdb(signal: np.ndarray, fs: int, record_name: str = 'ecg', out_dir: str = '.'):
        """
        Export to WFDB files using wfdb library. If wfdb not installed, prints message.
        """
        try:
            import wfdb
            import numpy as np
            p_signal = signal.reshape(-1, 1)
            wfdb.wrsamp(record_name=os.path.join(out_dir, record_name),
                        fs=int(fs),
                        units=['mV'],
                        sig_name=['ECG'],
                        p_signal=p_signal,
                        fmt=['16'])
            print(f"Saved WFDB files: {os.path.join(out_dir, record_name)}.*")
        except Exception as e:
            print(
                "WFDB export failed. Install wfdb (`pip install wfdb`) to enable this. Error:", e)

# ---------------------------
# Quick test routine (CLI)
# ---------------------------


def quick_test(dataset_train_dir: str = 'dataset/train'):
    print("=" * 60)
    print("Quick test: Improved ECG digitization pipeline (v2)")
    print("=" * 60)
    if not os.path.exists(dataset_train_dir):
        print(f"Dataset train directory not found at: {dataset_train_dir}")
        return
    # find first record folder containing PNGs
    records = [d for d in sorted(os.listdir(dataset_train_dir)) if os.path.isdir(
        os.path.join(dataset_train_dir, d))]
    if not records:
        print("No record folders found in dataset/train")
        return
    chosen = None
    for rec in records:
        p = os.path.join(dataset_train_dir, rec)
        imgs = glob.glob(os.path.join(p, '*.png')) + glob.glob(os.path.join(p,
                                                                            '*.jpg')) + glob.glob(os.path.join(p, '*.jpeg'))
        if imgs:
            chosen = imgs[0]
            break
    if chosen is None:
        print("No images found in dataset/train subfolders")
        return
    print("Using sample image:", chosen)
    # Run preprocessing visualization
    ECGDataAnalyzerV2.visualize_preprocessing(
        chosen, out_path='preprocessing_v2_demo.png')
    # Run extraction and overlay saving
    results = ECGGroundTruthExtractorV2.extract_all_leads_from_image(
        chosen, num_points=1024, save_overlays=True, out_prefix='sample')
    # If at least one lead extracted, plot first's waveform
    if results:
        first_name = next(iter(results.keys()))
        signal = results[first_name]['signal']
        # Save waveform plot
        plt.figure(figsize=(10, 3))
        plt.plot(signal, linewidth=1, color='red')
        plt.title(f'Extracted waveform ({first_name})')
        plt.xlabel('Sample Index')
        plt.ylabel('Normalized Amplitude')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('extracted_waveform_v2.png', dpi=150)
        plt.close()
        print("Saved extracted_waveform_v2.png")
        # Export first signal
        TimeSeriesExporterV2.export_to_csv(
            signal, 'sample_lead_signal.csv', fs=None)
        TimeSeriesExporterV2.export_to_numpy(
            signal, 'sample_lead_signal.npz', fs=None)
    print("Quick test complete. Check generated files in current directory.")


# ---------------------------
# If run as script
# ---------------------------
if __name__ == '__main__':
    # simple CLI: support optional argument path to a specific image
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if os.path.isfile(arg):
            print("Running extraction on provided image:", arg)
            _ = ECGGroundTruthExtractorV2.extract_all_leads_from_image(
                arg, num_points=1024, save_overlays=True, out_prefix='provided')
        else:
            print("Provided path is not a file. Running dataset quick test.")
            quick_test(dataset_train_dir=arg)
    else:
        quick_test()
