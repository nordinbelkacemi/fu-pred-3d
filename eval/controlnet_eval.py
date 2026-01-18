"""ControlNet evaluation module.

This module provides the main evaluation pipeline for ControlNet predictions,
supporting both validation (during training) and testing workflows.
"""

from logging import Logger
from pathlib import Path

import pandas as pd
import torch.distributed as dist
import numpy as np

from .metrics import METRICS_REGISTRY
from .metrics_inputs import get_eval_datalist, compute_metrics_inputs
from .utils import load_data, gather_results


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
    
    Args:
        dataloader: DataLoader with dataset.data as the datalist (already partitioned).
        run_dir: Run directory containing predictions.
        metrics: List of metric names to compute.
        prev_run_dir: If provided, skip computing metric inputs (use existing).
        args: Namespace with data_base_dir.
        logger: Logger instance.
        
    Returns:
        DataFrame with computed metrics, including mean and std rows.
    """
    eval_datalist = get_eval_datalist(
        datalist=dataloader.dataset.data,
        data_base_dir=args.data_base_dir,
        run_dir=run_dir if not prev_run_dir else prev_run_dir,
        metric_names=metrics,
    )
    
    if not prev_run_dir:
        compute_metrics_inputs(eval_datalist, metrics, logger)
        
        if dist.is_initialized():
            dist.barrier()
    
    logger.info(f"Computing metrics for {len(eval_datalist)} samples")
    results = compute_metrics(eval_datalist, metrics, logger)
    
    if dist.is_initialized():
        results = gather_results(results)
    
    results = add_mean_std_rows(results)
    
    return results


def compute_metrics(
    datalist: list[dict],
    metric_names: list[str],
    logger: Logger,
) -> list[dict]:
    """Compute metrics for all samples using registered metrics.
    
    Loads all required files once per sample, then passes loaded data to each metric.
    """
    metrics = [METRICS_REGISTRY[name]() for name in metric_names]
    
    results = []
    for idx, sample in enumerate(datalist):
        logger.info(f"Computing metrics for sample {idx + 1}/{len(datalist)}")
        
        all_paths = {}
        for metric in metrics:
            all_paths.update(sample[metric.name]["metric_input_paths"])
        
        data = load_data(all_paths)
        
        result = {}
        for metric in metrics:
            result.update(metric.compute(data))
        results.append(result)
    
    return results


def add_mean_std_rows(results: list[dict]) -> pd.DataFrame:
    mean_dict = {"image": "mean"}
    std_dict = {"image": "std"}
    
    for key in results[0].keys():
        if key != "image":
            vals = [res[key] for res in results if key in res and res[key] is not None]
            if vals:
                mean_dict[key] = np.mean(vals)
                std_dict[key] = np.std(vals)
    
    return pd.DataFrame(results + [mean_dict, std_dict])
