"""Metrics input computation module for ControlNet evaluation.

This module provides functionality to:
1. Build a datalist with all paths needed for metric computation
2. Compute segmentations and jacobians using external tools
"""

from logging import Logger
from pathlib import Path

import torch.distributed as dist
from monai.data import partition_dataset


def get_metrics_input_datalist(
    datalist: list[dict],
    data_base_dir: str,
    run_dir: str,
    metrics: list[str],
) -> list[dict]:
    """Build datalist with paths for predictions, segmentations, jacobians based on metrics.
    
    Creates a new datalist where each entry contains all file paths needed for metric
    computation, maintaining the same tree structure as the original dataset.
    
    Args:
        datalist: Original datalist from training/testing JSON.
        data_base_dir: Base directory of the dataset.
        run_dir: Run directory containing predictions.
        metrics: List of metrics to compute (e.g., ["mse", "dice", "jac_mae"]).
        
    Returns:
        List of dicts with keys:
        - gt: ground truth image path
        - pred: prediction path
        - pred_seg, gt_seg: (if "dice" in metrics) segmentation paths
        - pred_jac, gt_jac: (if "jac_mae" in metrics) jacobian paths
    """
    pred_dir = Path(run_dir) / "predictions"
    seg_dir = Path(run_dir) / "segmentations" if "dice" in metrics else None
    jac_dir = Path(run_dir) / "jacobians" if "jac_mae" in metrics else None
    
    metrics_datalist = []
    
    for entry in datalist:
        # Get relative path from data_base_dir
        gt_path = Path(entry["image"])
        relative_path = gt_path.relative_to(Path(data_base_dir))
        
        # Build new entry with prediction path
        new_entry = {
            "gt": str(gt_path),
            "pred": str(pred_dir / relative_path),
        }
        
        # Add segmentation paths if needed
        if seg_dir:
            stem = relative_path.stem.replace(".nii", "")
            seg_relative_dir = relative_path.parent
            new_entry["pred_seg"] = str(seg_dir / seg_relative_dir / f"{stem}_pred_seg.nii.gz")
            new_entry["gt_seg"] = str(seg_dir / seg_relative_dir / f"{stem}_gt_seg.nii.gz")
        
        # Add jacobian paths if needed
        if jac_dir:
            stem = relative_path.stem.replace(".nii", "")
            jac_relative_dir = relative_path.parent
            new_entry["pred_jac"] = str(jac_dir / jac_relative_dir / f"{stem}_pred_jac.nii.gz")
            new_entry["gt_jac"] = str(jac_dir / jac_relative_dir / f"{stem}_gt_jac.nii.gz")
            # Baseline needed for jacobian computation
            new_entry["baseline"] = entry.get("baseline", "")
        
        metrics_datalist.append(new_entry)
    
    return metrics_datalist


def compute_segmentations(datalist: list[dict], logger: Logger) -> None:
    """Compute segmentations for all samples using external tool.
    
    TODO: Implement using external segmentation tool (e.g., FSL FAST).
    For each entry in datalist:
    - Input: entry["gt"], entry["pred"]
    - Output: entry["gt_seg"], entry["pred_seg"]
    
    Args:
        datalist: Metrics input datalist with pred_seg and gt_seg paths.
        logger: Logger instance.
    """
    logger.info("Computing segmentations (TODO: implement with external tool)")
    # TODO: Implement segmentation computation
    pass


def compute_jacobians(datalist: list[dict], logger: Logger) -> None:
    """Compute jacobians for all samples using external tool.
    
    TODO: Implement using external registration tool (e.g., ANTs, Synthmorph).
    For each entry in datalist:
    - Input: entry["baseline"], entry["gt"], entry["pred"]
    - Output: entry["gt_jac"], entry["pred_jac"]
    
    Args:
        datalist: Metrics input datalist with pred_jac and gt_jac paths.
        logger: Logger instance.
    """
    logger.info("Computing jacobians (TODO: implement with external tool)")
    # TODO: Implement jacobian computation
    pass


def compute_metrics_inputs(
    datalist: list[dict],
    metrics: list[str],
    rank: int,
    logger: Logger,
) -> None:
    """Compute segmentations and/or jacobians based on requested metrics.
    
    In distributed mode, partitions the datalist so each rank processes only its
    subset. This enables parallel computation of segmentations and jacobians.
    
    Args:
        datalist: Metrics input datalist from get_metrics_input_datalist().
        metrics: List of metrics to compute.
        rank: Process rank for distributed training.
        logger: Logger instance.
    """
    if dist.is_initialized():
        datalist = partition_dataset(
            data=datalist,
            num_partitions=dist.get_world_size(),
            even_divisible=False,
        )[rank]
    
    if "dice" in metrics:
        compute_segmentations(datalist, logger)
    
    if "jac_mae" in metrics:
        compute_jacobians(datalist, logger)
