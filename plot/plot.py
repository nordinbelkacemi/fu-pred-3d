from argparse import Namespace
from pathlib import Path
import logging
import matplotlib.pyplot as plt
import nibabel as nib
import os
import numpy as np
from matplotlib import gridspec
import matplotlib.colors as mcolors

from utils.visualizer import get_roi_mask_center_indices
from monai.transforms import LoadImage

def plot_prediction(
    file_paths_dict: dict[str, str],
    mask_path: str,
    output_path: str,
    logger: logging.Logger,
    slice_indices: dict[str, int] = None,
    font_size: int = 15,
    scan_cmap: str = 'gray',
    dose_cmap: str = 'jet',
    background: str = 'black',
    vmin_vmax_scans: dict[str, tuple[float, float]] = None,
    colorbar: bool = True,
    clip_range: tuple[float, float] = None,
):
    """
    Plots 4 medical images across 3 rows (axial, sagittal, coronal):
    Baseline, Dose Map (with colorbar), Real Follow-up, Predicted Follow-up.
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
        mask = np.ones_like(list(images.values())[0])

    # Assume all images have the same shape
    H, W, D = list(images.values())[0].shape

    # All 3 orientations
    orientations = ['axial', 'sagittal', 'coronal']

    # Default to middle slices if not specified
    if slice_indices is None:
        slice_indices = {}
    if 'axial' not in slice_indices:
        slice_indices['axial'] = D // 2
    if 'sagittal' not in slice_indices:
        slice_indices['sagittal'] = W // 2
    if 'coronal' not in slice_indices:
        slice_indices['coronal'] = H // 2

    # Helper to extract slice
    def get_slice(data, orientation, idx):
        if orientation == 'axial':
            return np.rot90(data[:, :, idx])
        elif orientation == 'sagittal':
            return np.rot90(data[:, idx, :])
        elif orientation == 'coronal':
            return np.rot90(data[idx, :, :])
        else:
            raise ValueError(f"Unknown orientation: {orientation}")

    # Figure size calculation
    scale = 0.023
    max_slice_width = max([H, W, D])
    fig_width = 3 * max_slice_width * scale
    fig_height = 3 * max_slice_width * scale + 1.5  # 3 rows

    # Create figure with specified background
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor=background)

    # Create GridSpec: 3 rows, 5 columns
    # Columns: [Baseline] [Dose Map] [Colorbar] [Real Follow Up] [Predicted Follow Up]
    gs = gridspec.GridSpec(3, 5, figure=fig,
                          width_ratios=[4, 4, 0.15, 4, 4],
                          wspace=0.05,
                          hspace=0.15,
                          left=0.06, right=0.98,
                          top=0.92, bottom=0.02)

    text_color = 'white' if background == 'black' else 'black'

    # Column mapping: image index -> grid column
    col_mapping = [0, 1, 3, 4]  # Skip column 2 (reserved for colorbar)

    dose_im = None  # Store dose image for colorbar

    for row_idx, orientation in enumerate(orientations):
        idx = slice_indices[orientation]
        mask_slice = get_slice(mask, orientation, idx)

        for i, key in enumerate(expected_keys):
            col = col_mapping[i]
            ax = fig.add_subplot(gs[row_idx, col])
            data = images[key]
            slice_ = get_slice(data, orientation, idx)

            # Apply clipping if specified
            if clip_range is not None:
                slice_ = np.clip(slice_, clip_range[0], clip_range[1])

            # Display image based on type
            if key == 'Dose Map':
                masked_slice = slice_.copy().astype(float)
                masked_slice[mask_slice == 0] = np.nan

                valid_values = masked_slice[~np.isnan(masked_slice)]
                if len(valid_values) > 0:
                    vmin, vmax = valid_values.min(), valid_values.max()
                else:
                    vmin, vmax = 0, 1

                dose_im = ax.imshow(masked_slice, cmap=dose_cmap, aspect='equal', vmin=vmin, vmax=vmax)
            else:
                vmin, vmax = (None, None)
                if vmin_vmax_scans and key in vmin_vmax_scans:
                    vmin, vmax = vmin_vmax_scans[key]
                ax.imshow(slice_, cmap=scan_cmap, aspect='equal', vmin=vmin, vmax=vmax)

            # Column titles only on first row
            if row_idx == 0:
                ax.set_title(key, fontsize=font_size, color=text_color, pad=10)

            ax.set_facecolor(background)
            ax.axis('off')

        # Row label on the left
        row_label_ax = fig.add_subplot(gs[row_idx, 0])
        row_label_ax.set_visible(False)
        fig.text(0.02, row_label_ax.get_position().y0 + row_label_ax.get_position().height / 2,
                 orientation.capitalize(), fontsize=font_size, color=text_color,
                 ha='center', va='center', rotation=90)

    # Add colorbar next to dose map if requested
    if colorbar and dose_im is not None:
        # Use the middle row's dose map axis for vertical centering
        # Axes are added: 3 rows * 4 cols = 12 image axes, then 3 row_label axes
        # Middle row dose map: row 1, col index 1 -> axes index 4 + 1 = 5
        dose_ax = fig.axes[5]
        dose_pos = dose_ax.get_position()

        cbar_height = dose_pos.height * 0.6
        cbar_width = 0.01
        cbar_bottom = dose_pos.y0 + (dose_pos.height - cbar_height) / 2
        cbar_left = dose_pos.x1 - 0.01

        cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])
        cbar = plt.colorbar(dose_im, cax=cbar_ax, orientation='vertical')

        cbar.ax.tick_params(colors=text_color, labelsize=font_size-4, width=0.5, length=3)
        cbar.locator = plt.MaxNLocator(nbins=5)
        cbar.update_ticks()

    # Save figure
    plt.savefig(output_path, facecolor=background, bbox_inches='tight', dpi=150)
    logger.info(f"Saved prediction figure to {output_path}")
    plt.close(fig)


def plot_jacobian(
    file_paths_dict: dict[str, str],
    mask_path: str,
    output_path: str,
    logger: logging.Logger,
    slice_indices: dict[str, int] = None,
    font_size: int = 15,
    scan_cmap: str = 'gray',
    jac_cmap: str = 'jet',
    background: str = 'black',
    jac_vmin: float = 0.0,
    jac_vmax: float = 2.0,
    jac_threshold: float = 0.33,
):
    """
    Plots 3 medical images across 3 rows (axial, sagittal, coronal):
    Baseline, Real Follow-up, Predicted Follow-up.
    Jacobian determinants are overlaid on Real and Predicted Follow-up images.
    
    Args:
        file_paths_dict: Dict with keys 'Baseline Scan', 'Real Follow Up Scan', 
                        'Predicted Follow Up Scan', 'Real Follow Up Jacobian', 'Predicted Follow Up Jacobian'
        mask_path: Path to brain mask
        output_path: Output file path
        logger: Logger instance
        slice_indices: Dict with orientation -> slice index (axial, sagittal, coronal)
        font_size: Font size for titles
        scan_cmap: Colormap for scans
        jac_cmap: Colormap for Jacobian overlay
        background: Background color
        jac_vmin: Jacobian colormap minimum (0 = shrunk to nothing)
        jac_vmax: Jacobian colormap maximum (2 = doubled size)
        jac_threshold: Values within [1-threshold, 1+threshold] are masked (33% = 0.33)
    """
    
    # 3 columns: Baseline, Real Follow-up, Predicted Follow-up (no Dose Map)
    expected_keys = ['Baseline Scan', 'Real Follow Up Scan', 'Predicted Follow Up Scan']
    jacobian_keys = ['Real Follow Up Jacobian', 'Predicted Follow Up Jacobian']
    
    # Verify all required keys are present
    for key in expected_keys + jacobian_keys:
        if key not in file_paths_dict:
            raise ValueError(f"Missing required key: {key}")

    # Load images
    images = {}
    for key in expected_keys:
        if os.path.exists(file_paths_dict[key]):
            images[key] = nib.load(file_paths_dict[key]).get_fdata()
        else:
            raise FileNotFoundError(f"File not found for {key}: {file_paths_dict[key]}")
    
    # Load Jacobians
    jacobians = {}
    for key in jacobian_keys:
        if os.path.exists(file_paths_dict[key]):
            jacobians[key] = nib.load(file_paths_dict[key]).get_fdata()
        else:
            raise FileNotFoundError(f"File not found for {key}: {file_paths_dict[key]}")
    
    # Load mask
    if os.path.exists(mask_path):
        mask = nib.load(mask_path).get_fdata()
    else:
        mask = np.ones_like(list(images.values())[0])
    
    # Assume all images have the same shape
    H, W, D = list(images.values())[0].shape

    # All 3 orientations
    orientations = ['axial', 'sagittal', 'coronal']

    # Default to middle slices if not specified
    if slice_indices is None:
        slice_indices = {}
    if 'axial' not in slice_indices:
        slice_indices['axial'] = D // 2
    if 'sagittal' not in slice_indices:
        slice_indices['sagittal'] = W // 2
    if 'coronal' not in slice_indices:
        slice_indices['coronal'] = H // 2

    # Helper to extract slice
    def get_slice(data, orientation, idx):
        if orientation == 'axial':
            return np.rot90(data[:, :, idx])
        elif orientation == 'sagittal':
            return np.rot90(data[:, idx, :])
        elif orientation == 'coronal':
            return np.rot90(data[idx, :, :])
        else:
            raise ValueError(f"Unknown orientation: {orientation}")

    # Figure size calculation
    scale = 0.023
    max_slice_width = max([H, W, D])
    fig_width = 2.5 * max_slice_width * scale
    fig_height = 3 * max_slice_width * scale + 1.5  # 3 rows

    # Create figure with specified background
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor=background)

    # Create GridSpec: 3 rows, 3 columns
    gs = gridspec.GridSpec(3, 3, figure=fig,
                          width_ratios=[1, 1, 1],
                          wspace=0.05,
                          hspace=0.15,
                          left=0.06, right=0.92,
                          top=0.92, bottom=0.02)

    text_color = 'white' if background == 'black' else 'black'

    # Jacobian colormap normalization
    jac_norm = mcolors.Normalize(vmin=jac_vmin, vmax=jac_vmax)
    
    # Map follow-up images to their corresponding Jacobians
    jac_mapping = {
        'Real Follow Up Scan': 'Real Follow Up Jacobian',
        'Predicted Follow Up Scan': 'Predicted Follow Up Jacobian',
    }
    
    jac_im = None  # Store jacobian image for colorbar

    for row_idx, orientation in enumerate(orientations):
        idx = slice_indices[orientation]
        mask_slice = get_slice(mask, orientation, idx)

        for i, key in enumerate(expected_keys):
            ax = fig.add_subplot(gs[row_idx, i])
            data = images[key]
            slice_ = get_slice(data, orientation, idx)

            # Show grayscale background
            ax.imshow(slice_, cmap=scan_cmap, aspect='equal')
            
            # Overlay Jacobian if this is a follow-up image
            if key in jac_mapping:
                jac_key = jac_mapping[key]
                jac_data = jacobians[jac_key]
                jac_slice = get_slice(jac_data, orientation, idx)
                
                # Clip to [vmin, vmax] range
                jac_slice = np.clip(jac_slice, jac_vmin, jac_vmax)
                
                # Mask values near 1 (no change)
                masked_jac = np.ma.masked_inside(jac_slice, 1 - jac_threshold, 1 + jac_threshold)
                
                # Also mask outside the brain
                masked_jac = np.ma.masked_where(mask_slice == 0, masked_jac)
                
                # Overlay Jacobian with high alpha for vivid colors
                jac_im = ax.imshow(masked_jac, cmap=jac_cmap, norm=jac_norm, alpha=0.9)

            # Column titles only on first row
            if row_idx == 0:
                ax.set_title(key, fontsize=font_size, color=text_color, pad=10)
            ax.set_facecolor(background)
            ax.axis('off')

        # Row label on the left
        row_label_ax = fig.add_subplot(gs[row_idx, 0])
        row_label_ax.set_visible(False)
        fig.text(0.02, row_label_ax.get_position().y0 + row_label_ax.get_position().height / 2,
                 orientation.capitalize(), fontsize=font_size, color=text_color,
                 ha='center', va='center', rotation=90)

    # Add colorbar for Jacobian if we have an overlay
    if jac_im is not None:
        # Use the middle row's last axis for vertical centering
        # 3 rows * 3 cols = 9 image axes, then 3 row_label axes
        # Middle row last col: row 1, col 2 -> axes index 3 + 2 = 5
        mid_ax = fig.axes[5]
        mid_pos = mid_ax.get_position()

        cbar_height = mid_pos.height * 0.6
        cbar_width = 0.015
        cbar_bottom = mid_pos.y0 + (mid_pos.height - cbar_height) / 2
        cbar_left = mid_pos.x1 + 0.015

        cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])
        cbar = plt.colorbar(jac_im, cax=cbar_ax, orientation='vertical')

        cbar.ax.tick_params(colors=text_color, labelsize=font_size-4, width=0.5, length=3)
        cbar.locator = plt.MaxNLocator(nbins=5)
        cbar.update_ticks()
        
        cbar_ax.text(3.0, 0.5, 'Jacobian', ha='left', va='center', fontsize=font_size-4, 
                     color=text_color, rotation=90, transform=cbar_ax.transAxes)

    # Save figure
    plt.savefig(output_path, facecolor=background, bbox_inches='tight', dpi=150)
    logger.info(f"Saved Jacobian overlay figure to {output_path}")
    plt.close(fig)


def plot_segmentation(
    file_paths_dict: dict[str, str],
    output_path: str,
    logger: logging.Logger,
    slice_indices: dict[str, int] = None,
    font_size: int = 15,
    background: str = 'black',
):
    """
    Plots 2 segmentation images across 3 rows (axial, sagittal, coronal):
    GT Segmentation, Predicted Segmentation.
    No colorbar.
    
    Args:
        file_paths_dict: Dict with keys 'GT Segmentation', 'Predicted Segmentation'
        output_path: Output file path
        logger: Logger instance
        slice_indices: Dict with orientation -> slice index (axial, sagittal, coronal)
        font_size: Font size for titles
        background: Background color
    """
    
    expected_keys = ['GT Segmentation', 'Predicted Segmentation']
    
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
    
    # Assume all images have the same shape
    H, W, D = list(images.values())[0].shape

    # All 3 orientations
    orientations = ['axial', 'sagittal', 'coronal']

    # Default to middle slices if not specified
    if slice_indices is None:
        slice_indices = {}
    if 'axial' not in slice_indices:
        slice_indices['axial'] = D // 2
    if 'sagittal' not in slice_indices:
        slice_indices['sagittal'] = W // 2
    if 'coronal' not in slice_indices:
        slice_indices['coronal'] = H // 2

    # Helper to extract slice
    def get_slice(data, orientation, idx):
        if orientation == 'axial':
            return np.rot90(data[:, :, idx])
        elif orientation == 'sagittal':
            return np.rot90(data[:, idx, :])
        elif orientation == 'coronal':
            return np.rot90(data[idx, :, :])
        else:
            raise ValueError(f"Unknown orientation: {orientation}")

    # Figure size calculation
    scale = 0.023
    max_slice_width = max([H, W, D])
    fig_width = 1.7 * max_slice_width * scale  # 2 columns
    fig_height = 3 * max_slice_width * scale + 1.5  # 3 rows

    # Create figure with specified background
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor=background)

    # Create GridSpec: 3 rows, 2 columns
    gs = gridspec.GridSpec(3, 2, figure=fig,
                          width_ratios=[1, 1],
                          wspace=0.05,
                          hspace=0.15,
                          left=0.06, right=0.98,
                          top=0.92, bottom=0.02)

    text_color = 'white' if background == 'black' else 'black'
    
    # Colormap for segmentation (black to white)
    seg_cmap = 'gray'

    for row_idx, orientation in enumerate(orientations):
        idx = slice_indices[orientation]

        for i, key in enumerate(expected_keys):
            ax = fig.add_subplot(gs[row_idx, i])
            data = images[key]
            slice_ = get_slice(data, orientation, idx)

            # Display segmentation
            ax.imshow(slice_, cmap=seg_cmap, aspect='equal', vmin=0, vmax=3)

            # Column titles only on first row
            if row_idx == 0:
                ax.set_title(key, fontsize=font_size, color=text_color, pad=10)
            ax.set_facecolor(background)
            ax.axis('off')

        # Row label on the left
        row_label_ax = fig.add_subplot(gs[row_idx, 0])
        row_label_ax.set_visible(False)
        fig.text(0.02, row_label_ax.get_position().y0 + row_label_ax.get_position().height / 2,
                 orientation.capitalize(), fontsize=font_size, color=text_color,
                 ha='center', va='center', rotation=90)

    # Save figure
    plt.savefig(output_path, facecolor=background, bbox_inches='tight', dpi=150)
    logger.info(f"Saved segmentation figure to {output_path}")
    plt.close(fig)

def get_plot_datalist(
    datalist: list[dict],
    run_dir: str,
    args: Namespace,
) -> list[dict]:
    """Transform dataloader datalist into format needed for plotting.
    
    Uses paths directly from datalist instead of globbing/path construction.
    
    Args:
        datalist: Datalist from dataloader.dataset.data (already partitioned).
        run_dir: Run directory containing predictions.
        args: Namespace with data_base_dir, dose_filename, brain_mask_filename, roi_mask_filename.
        
    Returns:
        List of dicts with keys: pred, gt, baseline, dose, brain_mask, roi_mask, gt_jac, pred_jac, gt_seg, pred_seg
    """
    pred_dir = Path(run_dir) / "predictions"
    jac_dir = Path(run_dir) / "jacobians"
    seg_dir = Path(run_dir) / "segmentations"
    plot_datalist = []
    
    for sample in datalist:
        gt_path = Path(sample["image"])
        relative_path = gt_path.relative_to(Path(args.data_base_dir))
        pred_path = pred_dir / relative_path
        
        session_dir = gt_path.parent
        patient_dir = session_dir.parent
        
        # Build paths matching the metrics module structure
        stem = relative_path.stem.replace(".nii", "")
        jac_subdir = jac_dir / relative_path.parent
        seg_subdir = seg_dir / relative_path.parent
        
        plot_datalist.append({
            "pred": str(pred_path),
            "gt": str(gt_path),
            "baseline": sample["baseline"],
            "dose": sample["dose"],
            "brain_mask": str(session_dir / args.brain_mask_filename),
            "roi_mask": sample["roi_mask"],
            "gt_jac": str(jac_subdir / f"{stem}_gt_jac.nii.gz"),
            "pred_jac": str(jac_subdir / f"{stem}_pred_jac.nii.gz"),
            "gt_seg": str(seg_subdir / f"{stem}_gt_seg.nii.gz"),
            "pred_seg": str(seg_subdir / f"{stem}_pred_seg.nii.gz"),
        })
    
    return plot_datalist


def plot_predictions(
    dataloader,
    run_dir: str,
    args: Namespace,
    num_samples: int = None,
    logger: logging.Logger = None,
) -> list[dict[str, str]]:
    """Generate plots for predictions using dataloader's datalist.
    
    The dataloader is already partitioned.
    
    Args:
        dataloader: DataLoader with dataset.data as the datalist.
        run_dir: Run directory containing predictions.
        args: Namespace with required path configs.
        num_samples: Optional limit on number of samples to plot.
        logger: Logger instance.
        
    Returns:
        List of dicts with plot paths for each sample (local samples only).
    """
    datalist = dataloader.dataset.data
    if num_samples:
        datalist = datalist[:num_samples]
    
    plot_datalist = get_plot_datalist(datalist, run_dir, args)
    
    plot_dir = Path(run_dir) / "plots"
    plot_dir.mkdir(exist_ok=True, parents=True)
    
    logger.info(f"Making plots for {len(plot_datalist)} predictions")

    plot_paths_list = []
    for i, sample in enumerate(plot_datalist):
        logger.info(f"Making plots for prediction... ({i + 1}/{len(plot_datalist)})")

        pred_path = Path(sample["pred"])
        pred_dir = Path(run_dir) / "predictions"
        relative_path = pred_path.relative_to(pred_dir)
        
        # Create subdirectories in plot_dir matching prediction structure
        plot_subdir = plot_dir / relative_path.parent
        plot_subdir.mkdir(exist_ok=True, parents=True)

        plot_paths = {
            "middle_slices": str(plot_dir / relative_path).replace(".nii.gz", ".png"),
            "tumor_slices": str(plot_dir / relative_path).replace(".nii.gz", "_t.png"),
        }

        # Build plot_prediction inputs from sample
        file_paths_dict = {
            "Baseline Scan": sample["baseline"],
            "Dose Map": sample["dose"],
            "Real Follow Up Scan": sample["gt"],
            "Predicted Follow Up Scan": sample["pred"],
        }
        
        plot_prediction(
            file_paths_dict=file_paths_dict,
            mask_path=sample["brain_mask"],
            output_path=plot_paths["middle_slices"],
            logger=logger,
        )

        # Tumor-centered slice
        roi_mask = LoadImage(ensure_channel_first=True)(sample["roi_mask"]).squeeze()
        _, _, k = get_roi_mask_center_indices(roi_mask)
        
        plot_prediction(
            file_paths_dict=file_paths_dict,
            mask_path=sample["brain_mask"],
            output_path=plot_paths["tumor_slices"],
            slice_indices={"axial": k},
            logger=logger,
        )
        
        # Jacobian plots - only if both Jacobian files exist
        gt_jac_exists = Path(sample["gt_jac"]).exists()
        pred_jac_exists = Path(sample["pred_jac"]).exists()
        
        if gt_jac_exists and pred_jac_exists:
            logger.info(f"Jacobian files found, generating Jacobian plots...")
            
            plot_paths["middle_slices_jac"] = str(plot_dir / relative_path).replace(".nii.gz", "_jac.png")
            plot_paths["tumor_slices_jac"] = str(plot_dir / relative_path).replace(".nii.gz", "_t_jac.png")
            
            # Add Jacobian paths to file_paths_dict
            jac_file_paths_dict = {
                **file_paths_dict,
                "Real Follow Up Jacobian": sample["gt_jac"],
                "Predicted Follow Up Jacobian": sample["pred_jac"],
            }
            
            plot_jacobian(
                file_paths_dict=jac_file_paths_dict,
                mask_path=sample["brain_mask"],
                output_path=plot_paths["middle_slices_jac"],
                logger=logger,
            )
            
            plot_jacobian(
                file_paths_dict=jac_file_paths_dict,
                mask_path=sample["brain_mask"],
                output_path=plot_paths["tumor_slices_jac"],
                slice_indices={"axial": k},
                logger=logger,
            )
        else:
            logger.info(f"Jacobian files not found, skipping Jacobian plots")
        
        # Segmentation plots - only if both segmentation files exist
        gt_seg_exists = Path(sample["gt_seg"]).exists()
        pred_seg_exists = Path(sample["pred_seg"]).exists()
        
        if gt_seg_exists and pred_seg_exists:
            logger.info(f"Segmentation files found, generating segmentation plots...")
            
            plot_paths["middle_slices_seg"] = str(plot_dir / relative_path).replace(".nii.gz", "_seg.png")
            plot_paths["tumor_slices_seg"] = str(plot_dir / relative_path).replace(".nii.gz", "_t_seg.png")
            
            seg_file_paths_dict = {
                "GT Segmentation": sample["gt_seg"],
                "Predicted Segmentation": sample["pred_seg"],
            }
            
            plot_segmentation(
                file_paths_dict=seg_file_paths_dict,
                output_path=plot_paths["middle_slices_seg"],
                logger=logger,
            )
            
            plot_segmentation(
                file_paths_dict=seg_file_paths_dict,
                output_path=plot_paths["tumor_slices_seg"],
                slice_indices={"axial": k},
                logger=logger,
            )
        else:
            logger.info(f"Segmentation files not found, skipping segmentation plots")
        
        plot_paths_list.append(plot_paths)
    
    return plot_paths_list

