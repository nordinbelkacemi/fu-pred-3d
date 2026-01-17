import argparse
from argparse import Namespace
from pathlib import Path
import logging
import matplotlib.pyplot as plt
import nibabel as nib
import os
import numpy as np
from matplotlib import gridspec

from utils.diff_model_setting import setup_logging, load_configs
from utils.visualizer import get_roi_mask_center_indices
from monai.transforms import LoadImage

def plot_prediction(
    file_paths_dict: dict[str, str],
    mask_path: str,
    output_path: str,
    logger: logging.Logger,
    slice_indices: dict[str, int] = None,
    font_size: int = 12,
    scan_cmap: str = 'gray',
    dose_cmap: str = 'jet',
    background: str = 'black',
    vmin_vmax_scans: dict[str, tuple[float, float]] = None,
    colorbar: bool = True,
    clip_range: tuple[float, float] = None,
):
    """
    Plots 4 medical images in a row: Baseline, Dose Map (with colorbar), Real Follow-up, Predicted Follow-up.
    Uses GridSpec for precise layout control with colorbar next to dose map.
    Applies mask to dose map to remove background.
    """

    # Expected order of images
    expected_keys = ['Baseline Scan', 'Dose Map', 'Real Follow Up Scan', 'Predicted Follow Up Scan']

    # Verify all required keys are present
    for key in expected_keys:
        if key not in file_paths_dict:
            raise ValueError(f"Missing required key: {key}")

    # Load images
    images = {}
    for key in expected_keys:
        if os.path.exists(file_paths_dict[key]):
            images[key] = nib.load(file_paths_dict[key]).get_fdata()
        else:
            raise FileNotFoundError(f"File not found for {key}: {file_paths_dict[key]}")

    # Load mask
    if os.path.exists(mask_path):
        mask = nib.load(mask_path).get_fdata()
    else:
        # Create a dummy mask (all ones)
        mask = np.ones_like(list(images.values())[0])

    # Assume all images have the same shape
    H, W, D = list(images.values())[0].shape

    # Default to axial middle slice if not specified
    if slice_indices is None:
        slice_indices = {'axial': D // 2}
    orientation = list(slice_indices.keys())[0]
    idx = slice_indices[orientation]

    # Figure size calculation
    scale = 0.023
    max_slice_width = max([H, W, D])
    fig_width = 3 * max_slice_width * scale  # 4 images + colorbar space
    fig_height = max_slice_width * scale + 1.5

    # Create figure with specified background
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor=background)

    # Create GridSpec: 1 row, 5 columns
    # Columns: [Baseline] [Dose Map] [Colorbar] [Real Follow Up] [Predicted Follow Up]
    # Make colorbar column even thinner
    gs = gridspec.GridSpec(1, 5, figure=fig,
                          width_ratios=[4, 4, 0.15, 4, 4],  # Reduced from 0.3 to 0.15
                          wspace=0.05,
                          left=0.02, right=0.98,
                          top=0.85, bottom=0.15)

    text_color = 'white' if background == 'black' else 'black'

    # Column mapping: image index -> grid column
    col_mapping = [0, 1, 3, 4]  # Skip column 2 (reserved for colorbar)

    dose_im = None  # Store dose image for colorbar

    for i, key in enumerate(expected_keys):
        # Get the appropriate column
        col = col_mapping[i]
        ax = fig.add_subplot(gs[0, col])
        data = images[key]

        # Extract slice based on orientation
        if orientation == 'axial':
            slice_ = np.rot90(data[:, :, idx])
            mask_slice = np.rot90(mask[:, :, idx])
        elif orientation == 'sagittal':
            slice_ = np.rot90(data[:, idx, :])
            mask_slice = np.rot90(mask[:, idx, :])
        elif orientation == 'coronal':
            slice_ = np.rot90(data[idx, :, :])
            mask_slice = np.rot90(mask[idx, :, :])
        else:
            raise ValueError(f"Unknown orientation: {orientation}")

        # Apply clipping if specified
        if clip_range is not None:
            slice_ = np.clip(slice_, clip_range[0], clip_range[1])

        # Display image based on type
        if key == 'Dose Map':
            # Special handling for dose map with mask
            # Apply mask to dose data (set background to NaN for transparency)
            masked_slice = slice_.copy().astype(float)
            masked_slice[mask_slice == 0] = np.nan

            # Get vmin/vmax from non-masked values only
            valid_values = masked_slice[~np.isnan(masked_slice)]
            if len(valid_values) > 0:
                vmin, vmax = valid_values.min(), valid_values.max()
            else:
                vmin, vmax = 0, 1

            dose_im = ax.imshow(masked_slice, cmap=dose_cmap, aspect='equal', vmin=vmin, vmax=vmax)
        else:
            # Regular scans
            vmin, vmax = (None, None)
            if vmin_vmax_scans and key in vmin_vmax_scans:
                vmin, vmax = vmin_vmax_scans[key]
            ax.imshow(slice_, cmap=scan_cmap, aspect='equal', vmin=vmin, vmax=vmax)

        # Set title and styling
        ax.set_title(key, fontsize=font_size, color=text_color, pad=10)
        ax.set_facecolor(background)
        ax.set_xticks([])
        ax.set_yticks([])

    # Add colorbar next to dose map if requested
    if colorbar and dose_im is not None:
        # Get the dose map axis position for alignment
        dose_ax = fig.axes[1]  # Dose map is the second axis (index 1)
        dose_pos = dose_ax.get_position()

        # Create a smaller, centered colorbar
        # Make it shorter (60% of image height) and thinner
        cbar_height = dose_pos.height * 0.6
        cbar_width = 0.01  # Very thin
        cbar_bottom = dose_pos.y0 + (dose_pos.height - cbar_height) / 2  # Center vertically
        cbar_left = dose_pos.x1 - 0.01  # Small gap from dose map

        # Create custom axes for colorbar
        cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])
        cbar = plt.colorbar(dose_im, cax=cbar_ax, orientation='vertical')

        # Style the colorbar
        cbar.ax.tick_params(colors=text_color, labelsize=font_size-4, width=0.5, length=3)
        # Reduce number of ticks for cleaner look
        cbar.locator = plt.MaxNLocator(nbins=5)
        cbar.update_ticks()

    # Save figure
    plt.savefig(output_path, facecolor=background, bbox_inches='tight', dpi=150)
    logger.info(f"Saved medical imaging figure to {output_path}")
    plt.close(fig)


def get_plot_prediction_inputs(
    pred_path: Path,
    run_dir: str,
    args: Namespace,
    use_roi: bool = False
) -> dict:
    """
    Convert a prediction path to kwargs for plot_prediction.
    
    Args:
        pred_path: Absolute path to the prediction .nii.gz file.
        run_dir: Run directory path (predictions are in run_dir/predictions/).
        args: Namespace with data_base_dir, dose_filename, brain_mask_filename, roi_mask_filename.
        use_roi: If True, compute slice indices from ROI mask center.
    
    Returns:
        Dict with file_paths_dict, mask_path, and slice_indices.
    """
    # Get relative path from predictions dir (e.g., sub-XX/ses-XX/T1.nii.gz)
    predictions_dir = Path(run_dir) / "predictions"
    relative_path = pred_path.relative_to(predictions_dir)
    
    # Replace pred dir with data base dir to get GT path
    gt_path = Path(args.data_base_dir) / relative_path
    session_dir = gt_path.parent
    patient_dir = session_dir.parent

    baseline_path = patient_dir / "ses-01" / relative_path.name
    dose_path = patient_dir / args.dose_filename
    brain_mask_path = session_dir / args.brain_mask_filename
    roi_mask_path = session_dir / args.roi_mask_filename

    slice_indices = None
    if use_roi:
        roi_mask = LoadImage(ensure_channel_first=True)(roi_mask_path).squeeze()
        i, j, k = get_roi_mask_center_indices(roi_mask)
        slice_indices = {"axial": k} 
    
    return {
        "file_paths_dict": {
            "Baseline Scan": str(baseline_path),
            "Dose Map": str(dose_path),
            "Real Follow Up Scan": str(gt_path),
            "Predicted Follow Up Scan": str(pred_path),
        },
        "mask_path": str(brain_mask_path),
        "slice_indices": slice_indices,
    }

def plot_predictions(
    run_dir: str,
    args: Namespace,
    rank: int = 0,
    num_samples: int = None,
    logger: logging.Logger = None,
) -> list[dict[str, str]]:
    """Generate plots for predictions in a run directory.
    
    In distributed mode, partitions predictions across ranks.
    
    Args:
        run_dir: Run directory containing predictions.
        args: Namespace with required path configs.
        rank: Process rank for distributed execution.
        num_samples: Optional limit on number of samples to plot.
        logger: Logger instance.
        
    Returns:
        List of dicts with plot paths for each sample (local samples only).
    """
    import torch.distributed as dist
    from monai.data import partition_dataset
    
    pred_paths = sorted(list((Path(run_dir) / "predictions").glob("**/*.nii.gz")))
    if num_samples:
        pred_paths = pred_paths[:num_samples]
    
    # Partition across ranks for distributed plotting
    if dist.is_initialized():
        pred_paths = partition_dataset(
            data=pred_paths,
            num_partitions=dist.get_world_size(),
            even_divisible=False,
        )[rank]
    
    plot_dir = Path(run_dir) / "plots"
    plot_dir.mkdir(exist_ok=True, parents=True)
    
    logger.info(f"Making plots for {len(pred_paths)} predictions")

    plot_paths_list = []
    for i, pred_path in enumerate(pred_paths):
        logger.info(f"Making plots for prediction... ({i + 1}/{len(pred_paths)})")

        # Create subdirectories in plot_dir matching prediction structure
        relative_path = pred_path.relative_to(Path(run_dir) / "predictions")
        plot_subdir = plot_dir / relative_path.parent
        plot_subdir.mkdir(exist_ok=True, parents=True)

        plot_paths = {
            "middle_slices": str(plot_dir / relative_path).replace(".nii.gz", ".png"),
            "tumor_slices": str(plot_dir / relative_path).replace(".nii.gz", "_t.png"),
        }

        plot_prediction_inputs = get_plot_prediction_inputs(pred_path, run_dir, args)
        plot_prediction(**plot_prediction_inputs, output_path=plot_paths["middle_slices"], logger=logger)

        plot_prediction_inputs_t = get_plot_prediction_inputs(pred_path, run_dir, args, use_roi=True)
        plot_prediction(**plot_prediction_inputs_t, output_path=plot_paths["tumor_slices"], logger=logger)
        
        plot_paths_list.append(plot_paths)
    
    return plot_paths_list

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prediction plots")
    parser.add_argument("--env_config", default="./configs/env_config_controlnet_infer.json")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=None)

    args = parser.parse_args()
    load_configs(args, [args.env_config])

    logger = setup_logging("plotting")
    plot_predictions(
        run_dir=args.run_dir,
        args=args,
        num_samples=args.num_samples,
        logger=logger,
    )
