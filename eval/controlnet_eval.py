"""ControlNet evaluation module.

This module provides the main evaluation pipeline for ControlNet predictions,
supporting both validation (during training) and testing workflows.
"""

from logging import Logger
from pathlib import Path

import pandas as pd
import torch.distributed as dist
import numpy as np
from monai.transforms import Compose, LoadImaged, ClipIntensityPercentilesd, ScaleIntensityd
from torchmetrics.functional import (
    mean_squared_error as mse,
    mean_absolute_error as mae,
)
from torchmetrics.functional.image import (
    peak_signal_noise_ratio as psnr,
    structural_similarity_index_measure as ssim,
)
from torchmetrics.functional.segmentation import dice_score

from .metrics_inputs import get_metrics_input_datalist, compute_metrics_inputs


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
    dataloader,
    run_dir: str,
    metrics: list[str],
    prev_run_dir: str | None,
    args,
    logger: Logger,
) -> pd.DataFrame:
    """Run the full evaluation pipeline with distributed metrics computation.
    
    Uses dataloader's datalist which is already partitioned, eliminating
    the need for separate partitioning logic.
    
    Args:
        dataloader: DataLoader with dataset.data as the datalist (already partitioned).
        run_dir: Run directory containing predictions.
        metrics: List of metrics to compute.
        prev_run_dir: If provided, skip computing metric inputs (use existing).
        args: Namespace with data_base_dir.
        logger: Logger instance.
        
    Returns:
        DataFrame with computed metrics (all ranks get full results).
    """
    datalist = dataloader.dataset.data
    
    metrics_datalist = get_metrics_input_datalist(
        datalist=datalist,
        data_base_dir=args.data_base_dir,
        run_dir=run_dir if not prev_run_dir else prev_run_dir,
        metrics=metrics,
    )
    
    if not prev_run_dir:
        compute_metrics_inputs(metrics_datalist, metrics, logger)
        
        if dist.is_initialized():
            dist.barrier()
    
    logger.info(f"Computing metrics for {len(metrics_datalist)} samples")
    local_results = compute_metrics(metrics_datalist, metrics, logger)
    
    if dist.is_initialized():
        all_results_list = [None] * dist.get_world_size()
        dist.all_gather_object(all_results_list, local_results)
        all_results = [r for rank_results in all_results_list for r in rank_results]
    else:
        all_results = local_results
    
    return build_results_df(all_results)


def compute_metrics(
    datalist: list[dict],
    metrics: list[str],
    logger: Logger,
) -> list[dict]:
    """Compute metrics for a list of samples."""
    load_keys = ["gt", "pred"]
    if "dice" in metrics:
        load_keys.extend(["pred_seg", "gt_seg"])
    if "jac_mae" in metrics:
        load_keys.extend(["pred_jac", "gt_jac"])
    
    loader = Compose([
        LoadImaged(keys=load_keys, ensure_channel_first=True),
        ClipIntensityPercentilesd(keys=["gt"], lower=0.1, upper=99.9),
        ScaleIntensityd(keys=["gt"], minv=0.0, maxv=1.0),
    ])
    
    results = []
    for idx, sample in enumerate(datalist):
        logger.info(f"Computing metrics for sample {idx + 1}/{len(datalist)}")

        pred_path = sample["pred"]
        data = loader(sample)
        result = compute_sample_metrics(data, pred_path, metrics)
        results.append(result)
    
    return results


def compute_sample_metrics(data: dict, pred_path: str, metrics: list[str]) -> dict:
    """Compute metrics for a single sample.
    
    Args:
        data: Loaded data dict with gt, pred, and optional seg/jac keys.
        pred_path: Path to prediction file (for result identification).
        metrics: List of metrics to compute.
        
    Returns:
        Dict with metric values for this sample.
    """
    result = {"image": pred_path}
    
    gt_img = data["gt"].float()
    pred_img = data["pred"].float()
    
    if "mse" in metrics:
        result["mse"] = mse(pred_img, gt_img).item()
    
    if "psnr" in metrics:
        result["psnr"] = psnr(pred_img, gt_img, data_range=1.0).item()
    
    if "ssim" in metrics:
        pred_ssim = pred_img.permute(3, 0, 1, 2)
        gt_ssim = gt_img.permute(3, 0, 1, 2)
        result["ssim"] = ssim(pred_ssim, gt_ssim).item()
    
    if "dice" in metrics:
        pred_seg = data["pred_seg"].long()
        gt_seg = data["gt_seg"].long()
        
        dice_scores = dice_score(
            pred_seg.unsqueeze(0),
            gt_seg.unsqueeze(0),
            num_classes=4,
            input_format="index",
            average="none",
        ).squeeze().tolist()
        
        result["dice_bg"] = dice_scores[0]
        result["dice_csf"] = dice_scores[1]
        result["dice_gm"] = dice_scores[2]
        result["dice_wm"] = dice_scores[3]
        result["dice_mean"] = sum(dice_scores[1:]) / 3
    
    if "jac_mae" in metrics:
        pred_jac = data["pred_jac"].float()
        gt_jac = data["gt_jac"].float()
        # result["jac_mae"] = (pred_jac - gt_jac).abs().mean().item()
        result["jac_mae"] = mae(pred_jac, gt_jac).item()
    
    return result


def build_results_df(results: list[dict]) -> pd.DataFrame:
    """Build DataFrame from results list with mean/std rows."""
    if not results:
        return pd.DataFrame()
    
    mean_dict = {"image": "mean"}
    std_dict = {"image": "std"}
    
    for key in results[0].keys():
        if key != "image":
            vals = [res[key] for res in results if key in res and res[key] is not None]
            if vals:
                mean_dict[key] = sum(vals) / len(vals)
                std_dict[key] = (sum((v - mean_dict[key]) ** 2 for v in vals) / len(vals)) ** 0.5
    
    return pd.DataFrame(results + [mean_dict, std_dict])

