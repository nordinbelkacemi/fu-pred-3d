"""Metrics input computation module for ControlNet evaluation.

This module provides functionality to:
1. Build a datalist with all paths needed for metric computation
2. Compute metric inputs (segmentations, jacobians) using external tools
"""

from logging import Logger

from .metrics import Metric


def get_eval_datalist(
    datalist: list[dict],
    data_base_dir: str,
    run_dir: str,
    metric_names: list[str],
) -> list[dict]:
    """
    Returns list of dicts where each dict has format:
        {metric_name: {"pred_and_data_paths": {...}, "metric_input_paths": {...}}, ..., "fu_time": float}
    """
    metrics = [Metric.get(name)() for name in metric_names]
    metrics_datalist = []
    
    for sample in datalist:
        new_sample = {}
        for metric in metrics:
            new_sample[metric.name] = metric.get_paths(sample, run_dir, data_base_dir)
        # Preserve fu_time for time-based analysis
        new_sample["fu_time"] = sample.get("fu_time")
        metrics_datalist.append(new_sample)
    
    return metrics_datalist


def compute_metrics_inputs(
    datalist: list[dict],
    metric_names: list[str],
    logger: Logger,
) -> None:
    """Compute metric inputs (segmentations, jacobians, etc.) for all samples."""
    metrics = [Metric.get(name)() for name in metric_names]
    
    for sample in datalist:
        for metric in metrics:
            paths = sample[metric.name]
            metric.compute_inputs(
                paths["pred_and_data_paths"],
                paths["metric_input_paths"],
                logger,
            )
