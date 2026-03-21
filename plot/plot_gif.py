import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap

def get_slice(data, idx):
    """Extract axial slice and rotate 90 degrees to match typical view."""
    return np.rot90(data[:, :, idx])

def main():
    parser = argparse.ArgumentParser(description="Generate a GIF sweep of axial slices.")
    parser.add_argument("--run_dir", type=str, required=True, help="Path to the inference run directory.")
    parser.add_argument("--patient", type=str, required=True, help="Patient ID, e.g., sub-13")
    parser.add_argument("--session", type=str, required=True, help="Session ID, e.g., ses-02")
    parser.add_argument("--config", type=str, default="./configs/env_config_controlnet_infer.json", help="Path to env config")
    parser.add_argument("--fps", type=int, default=10, help="Frames per second for the GIF")
    args = parser.parse_args()

    # Load config to get data_base_dir and json_datalist_path
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    data_base_dir = Path(config["data_base_dir"])
    json_datalist_path = Path(config["json_datalist_path"])

    with open(json_datalist_path, 'r') as f:
        datalist = json.load(f)

    # Find the corresponding sample in the datalist
    sample = None
    target_substr = f"{args.patient}/{args.session}/"
    for split in ["train", "val", "test", "validation"]:
        if split in datalist:
            for item in datalist[split]:
                if target_substr in item.get("image", ""):
                    sample = item
                    break
        if sample is not None:
            break

    if sample is None:
        raise ValueError(f"Could not find patient {args.patient} and session {args.session} in {json_datalist_path}")

    gt_path = Path(sample["image"])
    baseline_path = Path(sample["baseline"])
    dose_path = Path(sample["dose"])
    mask_path = Path(sample["brain_mask"])

    relative_to_base = gt_path.relative_to(data_base_dir)
    pred_path = Path(args.run_dir) / "predictions" / relative_to_base

    if not pred_path.exists():
        # Fallback if names changed slightly
        pred_path = Path(args.run_dir) / "predictions" / args.patient / args.session / gt_path.name
        if not pred_path.exists():
            raise FileNotFoundError(f"Could not find prediction file at {pred_path}")

    print(f"Loading volumes...")
    gt_vol = nib.load(str(gt_path)).get_fdata()
    baseline_vol = nib.load(str(baseline_path)).get_fdata()
    dose_vol = nib.load(str(dose_path)).get_fdata()
    pred_vol = nib.load(str(pred_path)).get_fdata()
    
    # Prediction output is in range [0, 1], so rescale to match GT [0, 255]
    if pred_vol.max() <= 1.05:
        pred_vol = pred_vol * 255.0
        
    mask_vol = nib.load(str(mask_path)).get_fdata()

    # Crop based on mask to remove empty space
    coords = np.argwhere(mask_vol > 0)
    if len(coords) == 0:
        raise ValueError("Mask is completely empty.")

    hmin, wmin, dmin = coords.min(axis=0)
    hmax, wmax, dmax = coords.max(axis=0)

    # pad slightly
    pad = 10
    H, W, D = mask_vol.shape
    h0 = max(0, hmin - pad)
    h1 = min(H, hmax + pad + 1)
    w0 = max(0, wmin - pad)
    w1 = min(W, wmax + pad + 1)
    d0 = max(0, dmin)
    d1 = min(D, dmax + 1)

    print(f"Creating GIF across axial slices {d0} to {d1}...")
    frames = []

    # Use a static figure to save overhead
    # We want 1 row, 3 columns
    # Images after cropping are (h1-h0) by (w1-w0).
    # After rot90 (axial), they become (w1-w0) x (h1-h0)
    slice_h = w1 - w0
    slice_w = h1 - h0

    fig_width = 3 * 3  # 9 inches
    fig_height = 3     # 3 inches
    fig, axes = plt.subplots(1, 3, figsize=(fig_width, fig_height), facecolor='black')
    fig.subplots_adjust(left=0, right=1, top=0.9, bottom=0, wspace=0.01)

    for ax in axes:
        ax.axis('off')

    axes[0].set_title("Dose Map", color='white', fontsize=12)
    axes[1].set_title("Baseline", color='white', fontsize=12)
    axes[2].set_title("Real vs Predicted Follow-up", color='white', fontsize=12)

    # Fixed vmin/vmax for visual consistency
    scan_vmin = 0
    scan_vmax = np.percentile(gt_vol[mask_vol > 0], 99.5)
    dose_vmin = 0
    dose_vmax = 64

    # Pre-crop the volumes
    gt_crop = gt_vol[h0:h1, w0:w1, :]
    base_crop = baseline_vol[h0:h1, w0:w1, :]
    dose_crop = dose_vol[h0:h1, w0:w1, :]
    pred_crop = pred_vol[h0:h1, w0:w1, :]
    mask_crop = mask_vol[h0:h1, w0:w1, :]

    # Setup imshow objects once to update their data (faster than re-plotting)
    # Give them dummy data first
    dummy_data = np.zeros((slice_h, slice_w))
    im_dose = axes[0].imshow(dummy_data, cmap='jet', vmin=dose_vmin, vmax=dose_vmax)
    im_base = axes[1].imshow(dummy_data, cmap='gray', vmin=scan_vmin, vmax=scan_vmax)
    im_fu = axes[2].imshow(dummy_data, cmap='gray', vmin=scan_vmin, vmax=scan_vmax)

    for d in range(d0, d1):
        m_slice = get_slice(mask_crop, d)
        
        d_slice = get_slice(dose_crop, d)
        d_slice = np.where(m_slice > 0, d_slice, np.nan)
        im_dose.set_data(d_slice)

        b_slice = get_slice(base_crop, d)
        im_base.set_data(b_slice)

        r_slice = get_slice(gt_crop, d)
        p_slice = get_slice(pred_crop, d)

        # Frame A: Real
        im_fu.set_data(r_slice)
        fig.canvas.draw()
        image_data = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(Image.fromarray(image_data))

        # Frame B: Predicted
        im_fu.set_data(p_slice)
        fig.canvas.draw()
        
        # Capture frame safely without backend dependence
        image_data = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(Image.fromarray(image_data))

    plt.close(fig)

    output_dir = Path(args.run_dir) / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{args.patient}_{args.session}_axial_blinker_sweep.gif"

    duration_ms = int(1000 / args.fps)
    frames[0].save(
        out_path,
        format='GIF',
        append_images=frames[1:],
        save_all=True,
        duration=duration_ms,
        loop=0
    )

    print(f"GIF successfully saved to {out_path}")

if __name__ == "__main__":
    main()
