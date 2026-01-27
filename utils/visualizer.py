import matplotlib.pyplot as plt

import matplotlib
import torch
matplotlib.use('Agg')
from matplotlib.figure import Figure
import nibabel as nib
import numpy as np
import pandas as pd
from tabulate import tabulate
from mpl_toolkits.axes_grid1 import AxesGrid


def match_histograms_pred(pred_images, cond, num_modalities):
    """
    Match histograms of predicted images to baseline images
    pred_images: predicted images (B, C, H, W)
    cond: conditioning images including baseline images (B, C, H, W)
    num_modalities: number of modalities in the prediction
    """
    # Split the predictions and baseline images by modality
    pred_images = torch.clamp(pred_images, 0, 1)
    pred_modalities = torch.split(pred_images, 1, dim=1)
    base_modalities = torch.split(cond[:, :num_modalities], 1, dim=1)

    from skimage.exposure import match_histograms

    matched_modalities = []
    for pred, base in zip(pred_modalities, base_modalities):
        pred_np = pred.cpu().numpy()
        base_np = base.cpu().numpy()
        matched = torch.from_numpy(match_histograms(pred_np, base_np)).to(pred_images.device)
        matched_modalities.append(matched)

    # Concatenate back
    matched_images = torch.cat(matched_modalities, dim=1)
    return matched_images

def linear_scale_matching_pred(pred_images, cond, num_modalities):
    """
    Linear scale matching of predicted images to baseline images
    pred_images: predicted images (B, C, H, W)
    cond: conditioning images including baseline images (B, C, H, W)
    num_modalities: number of modalities in the prediction
    """
    # Split the predictions and baseline images by modality
    pred_images = torch.clamp(pred_images, 0, 1)
    pred_modalities = torch.split(pred_images, 1, dim=1)
    base_modalities = torch.split(cond[:, :num_modalities], 1, dim=1)

    def scale_to_target(source, target):
        source_min, source_max = source.min(), source.max()
        target_min, target_max = target.min(), target.max()

        normalized = (source - source_min) / (source_max - source_min)
        scaled = normalized * (target_max - target_min) + target_min
        return scaled

    scaled_modalities = []
    for pred, base in zip(pred_modalities, base_modalities):
        scaled = scale_to_target(pred, base)
        scaled_modalities.append(scaled)

    # Concatenate back
    scaled_images = torch.cat(scaled_modalities, dim=1)
    return scaled_images


def np_img_to_slices(np_img):
    """
    Convert np array to three np arrays, the axial, coronal, and sagittal views (tuple in that order)
    np_img: np array (H, W, D)
    """
    d, h, w = np_img.shape

    coronal = np.rot90(np_img[d // 2, :, :])   # H
    sagittal = np.rot90(np_img[:, h // 2, :])  # W
    axial = np.rot90(np_img[:, :, w // 2])     # D

    return axial, coronal, sagittal


def nifti_to_np_arrays(input_path):
    """
    Convert NIfTI file to three np arrays, the axial, coronal, and sagittal views (tuple in that order)
    input_path: path to the NIfTI file
    """
    img = nib.load(input_path).get_fdata()
    d, h, w = img.shape

    coronal = np.rot90(img[d // 2, :, :])   # H
    sagittal = np.rot90(img[:, h // 2, :])  # W
    axial = np.rot90(img[:, :, w // 2])     # D
    
    return axial, coronal, sagittal


def save_segmentation_plot(pred_seg, gt_seg, output_path):
    """Save side-by-side segmentation visualization.
    
    Args:
        pred_seg (np.ndarray): Predicted segmentation (H, W, D).
        gt_seg (np.ndarray): Ground truth segmentation (H, W, D).
        output_path (str): Path to save the visualization.
    """
    _, axes = plt.subplots(1, 2, figsize=(10, 6), facecolor='black')

    for ax in axes:
        ax.set_facecolor('black')
        ax.set_xticks([])
        ax.set_yticks([])

    axes[0].imshow(np.rot90(pred_seg[:, :, pred_seg.shape[2]//2]), cmap='gray', vmin=0, vmax=3)
    axes[0].set_title('Pred Segmentation', color='white', fontsize=18)
    axes[1].imshow(np.rot90(gt_seg[:, :, gt_seg.shape[2]//2]), cmap='gray', vmin=0, vmax=3)
    axes[1].set_title('GT Segmentation', color='white', fontsize=18)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_baseline_dose_gt_pred_plot(logger, baseline_path, dose_path, gt_path, pred_path, output_path):
    """Save side-by-side visualization of baseline, dose, ground truth, and prediction.
    
    Args:
        baseline_path (str): Path to the baseline image.
        dose_path (str): Path to the dose image.
        gt_path (str): Path to the ground truth image.
        pred_path (str): Path to the predicted image.
        output_path (str): Path to save the visualization.
    """
    baseline = nib.load(baseline_path).get_fdata()
    dose = nib.load(dose_path).get_fdata()
    gt = nib.load(gt_path).get_fdata()
    pred = nib.load(pred_path).get_fdata()

    fig, axes = plt.subplots(1, 4, figsize=(12, 5), facecolor='black')

    for ax in axes:
        ax.set_facecolor('black')
        ax.set_xticks([])
        ax.set_yticks([])

    axes[0].imshow(np.rot90(baseline[:, :, baseline.shape[2]//2]), cmap='gray')
    axes[0].set_title('Baseline', color='white')
    axes[1].imshow(np.rot90(dose[:, :, dose.shape[2]//2]), cmap='gray')
    axes[1].set_title('Dose', color='white')
    axes[2].imshow(np.rot90(gt[:, :, gt.shape[2]//2]), cmap='gray')
    axes[2].set_title('Ground Truth', color='white')
    axes[3].imshow(np.rot90(pred[:, :, pred.shape[2]//2]), cmap='gray')
    axes[3].set_title('Prediction', color='white')

    plt.tight_layout()
    logger.info(f"Saving plot to {output_path}")
    plt.savefig(output_path)
    plt.close()


# def make_metrics_latex_tables(logger, csv_path_or_df, out_txt_path="metrics_tables.txt"):
#     """
#     Generate pretty plain-text and LaTeX tables for MSE/PSNR/SSIM and Dice scores
#     from a metrics CSV or DataFrame. Saves both to a text file.
#     """
#     if isinstance(csv_path_or_df, str):
#         df = pd.read_csv(csv_path_or_df)
#     else:
#         df = csv_path_or_df.copy()
#     mean_row = df[df['image'] == 'mean'].iloc[0]
#     std_row = df[df['image'] == 'std'].iloc[0]

#     # --- Table 1: MSE, PSNR, SSIM ---
#     metrics_2d = ['mse_2d', 'psnr_2d', 'ssim_2d']
#     metrics_3d = ['mse_3d', 'psnr_3d', 'ssim_3d']
#     header1 = ["Method", "MSE", "PSNR", "SSIM"]

#     def fmt(mean, std):
#         return f"{float(mean):.3f} ± {float(std):.3f}"

#     # Pretty table data
#     pretty_rows1 = [
#         ["Baseline", "-", "-", "-"],
#         ["MAISI (2D tested)"] + [fmt(mean_row[m], std_row[m]) for m in metrics_2d],
#         ["MAISI (3D tested)"] + [fmt(mean_row[m], std_row[m]) for m in metrics_3d],
#     ]
#     pretty_table1 = tabulate(pretty_rows1, headers=header1, tablefmt="grid")

#     # LaTeX table data
#     latex_rows1 = [
#         "Baseline & - & - & - \\\\",
#         "MAISI (2D tested) & " + " & ".join(f"{float(mean_row[m]):.3f} $\\pm$ {float(std_row[m]):.3f}" for m in metrics_2d) + " \\\\",
#         "MAISI (3D tested) & " + " & ".join(f"{float(mean_row[m]):.3f} $\\pm$ {float(std_row[m]):.3f}" for m in metrics_3d) + " \\\\"
#     ]
#     table1 = [
#         "\\begin{tabular}{lccc}",
#         "\\toprule",
#         "Method & MSE & PSNR & SSIM \\\\",
#         "\\midrule",
#         *latex_rows1,
#         "\\bottomrule",
#         "\\end{tabular}"
#     ]

#     # --- Table 2: Dice ---
#     dice_cols_2d = ['dice_2d_bg', 'dice_2d_csf', 'dice_2d_gm', 'dice_2d_wm']
#     dice_cols_3d = ['dice_3d_bg', 'dice_3d_csf', 'dice_3d_gm', 'dice_3d_wm']
#     header2 = ["Method", "BG", "CSF", "GM", "WM", "All"]

#     def mean_of_means(means, stds):
#         mean_val = sum(float(m) for m in means) / len(means)
#         std_val = (sum(float(s)**2 for s in stds) / len(stds))**0.5
#         return fmt(mean_val, std_val)

#     # Pretty table data
#     pretty_rows2 = [
#         ["Baseline", "-", "-", "-", "-", "-"],
#         ["MAISI (2D tested)"] + [fmt(mean_row[m], std_row[m]) for m in dice_cols_2d] +
#             [mean_of_means([mean_row[m] for m in dice_cols_2d], [std_row[m] for m in dice_cols_2d])],
#         ["MAISI (3D tested)"] + [fmt(mean_row[m], std_row[m]) for m in dice_cols_3d] +
#             [mean_of_means([mean_row[m] for m in dice_cols_3d], [std_row[m] for m in dice_cols_3d])],
#     ]
#     pretty_table2 = tabulate(pretty_rows2, headers=header2, tablefmt="grid")

#     # LaTeX table data
#     latex_rows2 = [
#         "Baseline & - & - & - & - & - \\\\",
#         "MAISI (2D tested) & " + " & ".join(f"{float(mean_row[m]):.3f} $\\pm$ {float(std_row[m]):.3f}" for m in dice_cols_2d) +
#             f" & {mean_of_means([mean_row[m] for m in dice_cols_2d], [std_row[m] for m in dice_cols_2d]).replace('±', '$\\pm$')}" + " \\\\",
#         "MAISI (3D tested) & " + " & ".join(f"{float(mean_row[m]):.3f} $\\pm$ {float(std_row[m]):.3f}" for m in dice_cols_3d) +
#             f" & {mean_of_means([mean_row[m] for m in dice_cols_3d], [std_row[m] for m in dice_cols_3d]).replace('±', '$\\pm$')}" + " \\\\"
#     ]
#     table2 = [
#         "\\begin{tabular}{lccccc}",
#         "\\toprule",
#         "Method & BG & CSF & GM & WM & All \\\\",
#         "\\midrule",
#         *latex_rows2,
#         "\\bottomrule",
#         "\\end{tabular}"
#     ]

#     # --- Save to file ---
#     with open(out_txt_path, "w") as f:
#         f.write(pretty_table1)
#         f.write("\n\n")
#         f.write(pretty_table2)
#         f.write("\n\n")
#         f.write("Code for latex tables:\n\n")
#         f.write("\n".join(table1))
#         f.write("\n\n")
#         f.write("\n".join(table2))
#     logger.info(f"Pretty and LaTeX tables saved to {out_txt_path}")

#     return pretty_table1 + "\n\n" + pretty_table2 + "\n\nCode for latex tables:\n\n" + "\n".join(table1) + "\n\n" + "\n".join(table2)


def plot_nifti_columns(
    nifti_paths_dict: dict[str, str],
    vmin_vmax: tuple[tuple[float, float]],
    output_path: str,
    slice_indices: dict[str, int]=None,
    font_size: int=12,
    cmap: str='gray',
    background: str='black',
    clip_range: tuple[float, float] = None,
    colorbar: bool = False,
    logger=None,
):
    """
    Plot each NIfTI file as a column of slices based on specified orientations.
    Styling based on provided example: black background, white titles, no ticks.
    
    Args:
        nifti_paths_dict: e.g. {"Original": "path/to/gt.nii", "Reconstructed": "path/to/pred.nii"}
        vmin_vmax: tuple of (vmin, vmax) for image intensity scaling e.g. ((None, None), (0.2, 1.8))
        output_path: output figure path
        slice_indices: dict with keys from {'axial', 'sagittal', 'coronal'} specifying slice indices
                     If None, defaults to all three orientations with middle slices
        font_size: font size for titles
        cmap: colormap for the images
        background: background color for the figure
        colorbar: if True, adds colorbar at the end of each row
    """
    n_cols = len(nifti_paths_dict)

    if background == 'black':
        text_color = 'white'
    else:
        text_color = 'black'
    
    # Load images
    imgs = [nib.load(p) for p in nifti_paths_dict.values()]
    data_list = [img.get_fdata() for img in imgs]

    H, W, D = data_list[0].shape
    
    # Default to all orientations if not specified
    if slice_indices is None:
        slice_indices = {
            'axial': D // 2,
            'sagittal': W // 2,
            'coronal': H // 2,
        }
    else:
        for k, v in slice_indices.items():
            if k == 'axial' and v is None:
                slice_indices[k] = D // 2
            elif k == 'sagittal' and v is None:
                slice_indices[k] = W // 2
            elif k == 'coronal' and v is None:
                slice_indices[k] = H // 2
    
    # Get the orientations to plot
    orientations = list(slice_indices.keys())
    n_rows = len(orientations)
    
    # Estimate figure size with scale to keep slices visible but compact
    scale = 0.03
    max_slice_width = max([H, W, D])
    fig_width = n_cols * max_slice_width * scale
    fig_height = n_rows * max_slice_width * scale + 2
    
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor=background)
    
    # Create AxesGrid with colorbar at the end of each row
    if colorbar:
        grid = AxesGrid(fig, 111,
                       nrows_ncols=(n_rows, n_cols),
                       axes_pad=0.05,
                       cbar_location="right",
                       cbar_mode="edge",
                       cbar_size="5%",
                       cbar_pad="2%")
    else:
        grid = AxesGrid(fig, 111,
                       nrows_ncols=(n_rows, n_cols),
                       axes_pad=0.05)
    
    # Plot images
    for col, data in enumerate(data_list):
        col_label = list(nifti_paths_dict.keys())[col]
        grid[col].set_title(col_label, color=text_color, pad=10, fontsize=font_size)
        
        for row, orientation in enumerate(orientations):
            ax_idx = row * n_cols + col
            
            if orientation == 'axial':
                slice_ = np.rot90(data[:, :, slice_indices[orientation]])
            elif orientation == 'sagittal':
                slice_ = np.rot90(data[:, slice_indices[orientation], :])
            elif orientation == 'coronal':
                slice_ = np.rot90(data[slice_indices[orientation], :, :])
            else:
                raise ValueError(f"Unknown orientation: {orientation}")
            
            if clip_range is not None:
                slice_ = np.clip(slice_, clip_range[0], clip_range[1])

            vmin, vmax = vmin_vmax[col]
            im = grid[ax_idx].imshow(slice_, cmap=cmap, vmin=vmin, vmax=vmax)
            grid[ax_idx].set_facecolor(background)
            grid[ax_idx].axis('off')
            
            # Add colorbar for the last column of each row
            if colorbar and col == n_cols - 1:
                tick_vals = np.linspace(vmin, vmax, 5).tolist()
                cbar = grid.cbar_axes[row].colorbar(im, ticks=tick_vals)
                cbar.ax.set_yticklabels([f"{val:.1f}" for val in tick_vals], 
                                       color=text_color, fontsize=font_size)
    
    plt.savefig(output_path, facecolor=background, bbox_inches='tight')
    if logger:
        logger.info(f"Saved NIfTI columns plot to {output_path})")
    else:
        print(f"Saved NIfTI columns plot to {output_path}")
    plt.close(fig)


def get_roi_mask_center_indices(roi_mask: torch.Tensor) -> list[int, int, int]:
    """
    Get the center indices of a 3D mask.
    
    Args:
        roi_mask (torch.Tensor): A 3D torch tensor representing the mask.
        
    Returns:
        tuple[int, int, int]: The center indices (z, y, x).
    """
    roi_mask = roi_mask.cpu().numpy()
    mask_coords = np.argwhere(roi_mask > 0)
    if len(mask_coords) == 0:
        print("WARNING! The mask is empty, no non-zero elements found.")
        return list(np.array(roi_mask.shape) // 2)
    
    center_of_mass = mask_coords.mean(axis=0).astype(int)
    return center_of_mass.tolist()  # Convert to list of integers