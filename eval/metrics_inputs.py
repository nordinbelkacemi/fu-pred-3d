"""Metrics input computation module for ControlNet evaluation.

This module provides functionality to:
1. Build a datalist with all paths needed for metric computation
2. Compute metric inputs (segmentations, jacobians) using external tools
"""

from logging import Logger

from .metrics import METRICS_REGISTRY


def get_eval_datalist(
    datalist: list[dict],
    data_base_dir: str,
    run_dir: str,
    metric_names: list[str],
) -> list[dict]:
    """Build datalist with paths for each metric.
    
    Each sample in the returned datalist contains a dict per metric with
    pred_and_gt_paths and metric_input_paths.
    
    Args:
        datalist: Original datalist from training/testing JSON.
        data_base_dir: Base directory of the dataset.
        run_dir: Run directory containing predictions.
        metric_names: List of metric names to compute (e.g., ["mse", "dice"]).
        
    Returns:
        List of dicts where each dict has format:
        {metric_name: {"pred_and_gt_paths": {...}, "metric_input_paths": {...}}, ...}
    """
    metrics = [METRICS_REGISTRY[name]() for name in metric_names]
    metrics_datalist = []
    
    for sample in datalist:
        new_sample = {}
        for metric in metrics:
            new_sample[metric.name] = metric.get_paths(sample, run_dir, data_base_dir)
        metrics_datalist.append(new_sample)
    
    return metrics_datalist


def compute_metrics_inputs(
    datalist: list[dict],
    metric_names: list[str],
    logger: Logger,
) -> None:
    """Compute metric inputs (segmentations, jacobians, etc.) for all samples.
    
    Args:
        datalist: Metrics input datalist from get_metrics_input_datalist().
        metric_names: List of metric names.
        logger: Logger instance.
    """
    metrics = [METRICS_REGISTRY[name]() for name in metric_names]
    
    for sample in datalist:
        for metric in metrics:
            paths = sample[metric.name]
            metric.compute_inputs(
                paths["pred_and_gt_paths"],
                paths["metric_input_paths"],
                logger,
            )
