from argparse import Namespace
from pathlib import Path
import logging
import matplotlib.pyplot as plt
import nibabel as nib
import os
import numpy as np
from matplotlib import gridspec
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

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

    # Compute slice dimensions for each orientation (after rot90)
    # rot90 swaps rows/cols, so shape (R,C) -> (C,R)
    slice_dims = {}  # orientation -> (height_px, width_px)
    for o in orientations:
        if o == 'axial':      # data[:,:,idx] -> (H,W) -> rot90 -> (W,H)
            slice_dims[o] = (W, H)
        elif o == 'sagittal':  # data[:,idx,:] -> (H,D) -> rot90 -> (D,H)
            slice_dims[o] = (D, H)
        elif o == 'coronal':   # data[idx,:,:] -> (W,D) -> rot90 -> (D,W)
            slice_dims[o] = (D, W)

    # All columns show same-shaped images per row, so column width = max width across rows
    max_width_px = max(sd[1] for sd in slice_dims.values())

    # Row heights in pixels (the height of each row's images)
    row_height_px = [slice_dims[o][0] for o in orientations]

    # Figure width: 4 columns, each col_width inches
    scale = 0.015  # inches per pixel
    col_width = max_width_px * scale
    fig_width = 4 * col_width

    # Figure height: sum of row heights (in inches) + colorbar + minimal margins
    cbar_height_inches = 0.15  # absolute height for colorbar strip
    top_margin_inches = 0.35   # minimal space for titles
    bottom_margin_inches = 0.25
    grid_height = sum(rh * scale for rh in row_height_px)
    fig_height = grid_height + cbar_height_inches + top_margin_inches + bottom_margin_inches

    top = 1 - top_margin_inches / fig_height
    bottom = (bottom_margin_inches + cbar_height_inches) / fig_height

    # Height ratios: proportional to pixel heights for image rows, colorbar is fixed
    # Convert cbar to the same units as the row pixel heights
    cbar_ratio_in_px = cbar_height_inches / scale
    height_ratios = row_height_px + [cbar_ratio_in_px]

    # Create figure with specified background
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor=background)

    # Create GridSpec: 4 rows (3 image + 1 colorbar), 4 columns
    gs = gridspec.GridSpec(4, 4, figure=fig,
                          width_ratios=[1, 1, 1, 1],
                          height_ratios=height_ratios,
                          wspace=0,
                          hspace=0,
                          left=0.0, right=1.0,
                          top=top, bottom=bottom)

    text_color = 'white' if background == 'black' else 'black'


    dose_im = None  # Store dose image for colorbar

    for row_idx, orientation in enumerate(orientations):
        idx = slice_indices[orientation]
        mask_slice = get_slice(mask, orientation, idx)

        for i, key in enumerate(expected_keys):
            ax = fig.add_subplot(gs[row_idx, i])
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
                    # Guard against vmin == vmax (uniform dose)
                    if vmin == vmax:
                        vmax = vmin + 1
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
                ax.set_title(key, fontsize=font_size, color=text_color, pad=3)

            ax.set_facecolor(background)
            ax.axis('off')



    # Add horizontal colorbar below the dose map column
    if colorbar and dose_im is not None:
        cbar_ax = fig.add_subplot(gs[3, 1])  # Row 3, column 1 (dose column)
        cbar = plt.colorbar(dose_im, cax=cbar_ax, orientation='horizontal')

        cbar.ax.tick_params(colors=text_color, labelsize=font_size-4, width=0.5, length=3)
        cbar.locator = plt.MaxNLocator(nbins=5)
        cbar.update_ticks()

    # Save figure
    plt.savefig(output_path, facecolor=background, dpi=150, pad_inches=0)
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
    jac_vmin: float = -1.0,
    jac_vmax: float = 1.0,
    jac_threshold: float = 0.1,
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

    # Compute slice dimensions for each orientation (after rot90)
    slice_dims = {}  # orientation -> (height_px, width_px)
    for o in orientations:
        if o == 'axial':      # data[:,:,idx] -> (H,W) -> rot90 -> (W,H)
            slice_dims[o] = (W, H)
        elif o == 'sagittal':  # data[:,idx,:] -> (H,D) -> rot90 -> (D,H)
            slice_dims[o] = (D, H)
        elif o == 'coronal':   # data[idx,:,:] -> (W,D) -> rot90 -> (D,W)
            slice_dims[o] = (D, W)

    # All columns show same-shaped images per row, so column width = max width across rows
    max_width_px = max(sd[1] for sd in slice_dims.values())

    # Row heights in pixels (the height of each row's images)
    row_height_px = [slice_dims[o][0] for o in orientations]

    # Figure width: 3 columns (tight, no gaps), each col_width inches
    scale = 0.015  # inches per pixel
    col_width = max_width_px * scale
    fig_width = 3 * col_width

    # Figure height: sum of row heights (in inches) + colorbar + minimal margins
    cbar_height_inches = 0.20  # Increased to prevent label clipping
    top_margin_inches = 0.35   # minimal space for titles
    bottom_margin_inches = 0.25
    grid_height = sum(rh * scale for rh in row_height_px)
    fig_height = grid_height + cbar_height_inches + top_margin_inches + bottom_margin_inches

    top = 1 - top_margin_inches / fig_height
    bottom = (bottom_margin_inches + cbar_height_inches) / fig_height

    # Height ratios: proportional to pixel heights for image rows, colorbar is fixed
    # Convert cbar to the same units as the row pixel heights
    cbar_ratio_in_px = cbar_height_inches / scale
    height_ratios = row_height_px + [cbar_ratio_in_px]

    # Create figure with specified background
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor=background)

    # Create GridSpec: 4 rows (3 image + 1 colorbar), 3 columns (tight)
    gs = gridspec.GridSpec(4, 3, figure=fig,
                          width_ratios=[1, 1, 1],
                          height_ratios=height_ratios,
                          wspace=0,
                          hspace=0,
                          left=0.0, right=1.0,
                          top=top, bottom=bottom)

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
                ax.set_title(key, fontsize=font_size, color=text_color, pad=3)
            ax.set_facecolor(background)
            ax.axis('off')



    # Add narrow horizontal colorbar centered between Real and Predicted columns
    if jac_im is not None:
        # Create invisible dummy axis spanning columns 1-2 for positioning
        dummy_ax = fig.add_subplot(gs[3, 1:3])
        dummy_ax.axis('off')
        
        # Create narrow inset colorbar centered in the dummy axis
        cbar_ax = inset_axes(dummy_ax,
                            width="50%",  # 50% of dummy axis width (= width of 1 scan)
                            height="100%",  # Full height
                            loc='center',  # Center it
                            borderpad=0)
        
        cbar = plt.colorbar(jac_im, cax=cbar_ax, orientation='horizontal')
        cbar.ax.tick_params(colors=text_color, labelsize=font_size-4, width=0.5, length=3, pad=2)
        cbar.locator = plt.MaxNLocator(nbins=5)
        cbar.update_ticks()
        cbar.set_label('Jacobian', fontsize=font_size-6, color=text_color, labelpad=2)

    # Save figure
    plt.savefig(output_path, facecolor=background, dpi=150, pad_inches=0)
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

    # Compute slice dimensions for each orientation (after rot90)
    slice_dims = {}  # orientation -> (height_px, width_px)
    for o in orientations:
        if o == 'axial':      # data[:,:,idx] -> (H,W) -> rot90 -> (W,H)
            slice_dims[o] = (W, H)
        elif o == 'sagittal':  # data[:,idx,:] -> (H,D) -> rot90 -> (D,H)
            slice_dims[o] = (D, H)
        elif o == 'coronal':   # data[idx,:,:] -> (W,D) -> rot90 -> (D,W)
            slice_dims[o] = (D, W)

    # All columns show same-shaped images per row, so column width = max width across rows
    max_width_px = max(sd[1] for sd in slice_dims.values())

    # Row heights in pixels (the height of each row's images)
    row_height_px = [slice_dims[o][0] for o in orientations]

    # Figure width: 2 columns (segmentation), each col_width inches
    scale = 0.015  # inches per pixel
    col_width = max_width_px * scale
    fig_width = 2 * col_width

    # Figure height: sum of row heights (in inches) + minimal margins (no colorbar)
    top_margin_inches = 0.35   # minimal space for titles
    bottom_margin_inches = 0.05
    grid_height = sum(rh * scale for rh in row_height_px)
    fig_height = grid_height + top_margin_inches + bottom_margin_inches

    top = 1 - top_margin_inches / fig_height
    bottom = bottom_margin_inches / fig_height

    # Height ratios: proportional to pixel heights for image rows
    height_ratios = row_height_px

    # Create figure with specified background
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor=background)

    # Create GridSpec: 3 rows, 2 columns (no colorbar row)
    gs = gridspec.GridSpec(3, 2, figure=fig,
                          width_ratios=[1, 1],
                          height_ratios=height_ratios,
                          wspace=0,
                          hspace=0,
                          left=0.0, right=1.0,
                          top=top, bottom=bottom)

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
                ax.set_title(key, fontsize=font_size, color=text_color, pad=3)
            ax.set_facecolor(background)
            ax.axis('off')



    # Save figure
    plt.savefig(output_path, facecolor=background, dpi=150, pad_inches=0)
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

