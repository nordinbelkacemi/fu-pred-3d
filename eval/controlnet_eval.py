"""ControlNet evaluation module.

This module provides the main evaluation pipeline for ControlNet predictions,
supporting both validation (during training) and testing workflows.
"""

from logging import Logger
from pathlib import Path

import pandas as pd
import torch.distributed as dist
from monai.transforms import Compose, LoadImaged, ClipIntensityPercentilesd, ScaleIntensityd
from torchmetrics.functional import mean_squared_error as mse
from torchmetrics.functional.image import (
    peak_signal_noise_ratio as psnr,
    structural_similarity_index_measure as ssim,
)
from torchmetrics.functional.segmentation import dice_score

from .metrics_inputs import get_metrics_input_datalist, compute_metrics_inputs


def compute_metrics(
    datalist: list[dict],
    metrics: list[str],
    logger: Logger,
) -> pd.DataFrame:
    """Compute metrics for all samples.
    
    Args:
        datalist: Metrics input datalist from get_metrics_input_datalist().
        metrics: List of metrics to compute (e.g., ["mse", "psnr", "ssim", "dice", "jac_mae"]).
        logger: Logger instance.
        
    Returns:
        DataFrame with per-sample metrics and summary statistics (mean, std).
    """
    logger.info(f"Computing metrics: {metrics}")
    
    # Build loader for required keys
    load_keys = ["gt", "pred"]
    if "dice" in metrics:
        load_keys.extend(["pred_seg", "gt_seg"])
    if "jac_mae" in metrics:
        load_keys.extend(["pred_jac", "gt_jac"])
    
    # GT gets same preprocessing as training: ClipIntensityPercentiles + ScaleIntensity
    # Predictions are already in [0,1] from autoencoder, no preprocessing needed
    loader = Compose([
        LoadImaged(keys=load_keys, ensure_channel_first=True),
        ClipIntensityPercentilesd(keys=["gt"], lower=0.1, upper=99.9),
        ScaleIntensityd(keys=["gt"], minv=0.0, maxv=1.0),
    ])
    
    results = []
    
    for idx, entry in enumerate(datalist):
        logger.info(f"Computing metrics for sample {idx + 1}/{len(datalist)}")
        
        # Load data (GT is preprocessed to [0,1], pred is already [0,1])
        data = loader(entry)
        result = {"image": entry["pred"]}
        
        # Get images as tensors
        gt_img = data["gt"].float()
        pred_img = data["pred"].float()
        
        # Calculate basic metrics
        if "mse" in metrics:
            result["mse"] = mse(pred_img, gt_img).item()
        
        if "psnr" in metrics:
            result["psnr"] = psnr(pred_img, gt_img, data_range=1.0).item()
        
        if "ssim" in metrics:
            # For 3D: (1, H, W, D) -> (D, 1, H, W), treat depth slices as batch
            pred_ssim = pred_img.permute(3, 0, 1, 2)
            gt_ssim = gt_img.permute(3, 0, 1, 2)
            result["ssim"] = ssim(pred_ssim, gt_ssim).item()
        
        # Dice score from precomputed segmentations
        if "dice" in metrics:
            pred_seg = data["pred_seg"].long()
            gt_seg = data["gt_seg"].long()
            
            dice_scores = dice_score(
                pred_seg.unsqueeze(0),  # (1, C, H, W, D)
                gt_seg.unsqueeze(0),    # (1, C, H, W, D)
                num_classes=4,
                input_format="index",
                average="none",
            ).squeeze().tolist()
            
            result["dice_bg"] = dice_scores[0]
            result["dice_csf"] = dice_scores[1]
            result["dice_gm"] = dice_scores[2]
            result["dice_wm"] = dice_scores[3]
            result["dice_mean"] = sum(dice_scores[1:]) / 3  # Exclude background
        
        # Jacobian MAE from precomputed jacobians
        if "jac_mae" in metrics:
            pred_jac = data["pred_jac"].float()
            gt_jac = data["gt_jac"].float()
            result["jac_mae"] = (pred_jac - gt_jac).abs().mean().item()
        
        results.append(result)
    
    # Calculate mean and std
    if results:
        mean_dict = {"image": "mean"}
        std_dict = {"image": "std"}
        
        for key in results[0].keys():
            if key != "image":
                vals = [res[key] for res in results if key in res and res[key] is not None]
                if vals:
                    mean_dict[key] = sum(vals) / len(vals)
                    std_dict[key] = (sum((v - mean_dict[key]) ** 2 for v in vals) / len(vals)) ** 0.5
        
        results.append(mean_dict)
        results.append(std_dict)
    
    return pd.DataFrame(results)


def get_metrics_means(results_df: pd.DataFrame) -> dict[str, float]:
    """Extract mean values from results DataFrame as dict.
    
    Args:
        results_df: DataFrame from compute_metrics() with mean row.
        
    Returns:
        Dict mapping metric names to mean values.
    """
    mean_row = results_df.iloc[-2]  # Second to last row is mean
    return {col: mean_row[col] for col in mean_row.index if col != "image"}


def save_metrics(results_df: pd.DataFrame, output_path: Path) -> None:
    """Save metrics DataFrame to CSV.
    
    Args:
        results_df: DataFrame from compute_metrics().
        output_path: Path to save CSV file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False, float_format="%.4f")


def evaluate_predictions(
    datalist: list[dict],
    data_base_dir: str,
    run_dir: str,
    metrics: list[str],
    prev_run_dir: str | None,
    rank: int,
    logger: Logger,
) -> pd.DataFrame | None:
    """Run the full evaluation pipeline.
    
    This function handles:
    1. Building metrics input datalist with all required paths
    2. Computing metric inputs (segmentations, jacobians) if prev_run_dir is None
    3. Synchronizing distributed processes
    4. Computing metrics from loaded files (only on rank 0)
    
    Args:
        datalist: Original datalist from training/testing JSON.
        data_base_dir: Base directory of the dataset.
        run_dir: Run directory containing predictions.
        metrics: List of metrics to compute.
        prev_run_dir: If provided, skip computing metric inputs (use existing).
        rank: Process rank for distributed training.
        logger: Logger instance.
        
    Returns:
        DataFrame with computed metrics (only on rank 0), None otherwise.
    """
    metrics_datalist = get_metrics_input_datalist(
        datalist=datalist,
        data_base_dir=data_base_dir,
        run_dir=run_dir if not prev_run_dir else prev_run_dir,
        metrics=metrics,
    )
    
    if not prev_run_dir:
        compute_metrics_inputs(metrics_datalist, metrics, rank, logger)
        
        if dist.is_initialized():
            dist.barrier()
    
    if rank == 0:
        results_df = compute_metrics(metrics_datalist, metrics, logger)
        return results_df
    
    return None

