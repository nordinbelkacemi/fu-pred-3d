"""Extensible metrics system for ControlNet evaluation.

This module provides a base Metric class and registry pattern for adding new metrics.
Each metric defines its file paths and computation logic.
"""

from abc import ABC, abstractmethod
from logging import Logger
from pathlib import Path

from torchmetrics.functional import (
    mean_squared_error as mse,
    mean_absolute_error as mae,
)
from torchmetrics.functional.image import (
    peak_signal_noise_ratio as psnr,
    structural_similarity_index_measure as ssim,
)
from torchmetrics.functional.segmentation import dice_score as dice


METRICS_REGISTRY: dict[str, type["Metric"]] = {}


def register_metric(cls):
    """Decorator to register a metric class."""
    METRICS_REGISTRY[cls.name] = cls
    return cls


class Metric(ABC):
    """Base class for metrics.
    
    Each metric defines:
    - name: Identifier used in config (e.g., "mse", "dice")
    - output_dir: Subdirectory for computed files (e.g., "segmentations")
    - get_paths(): Returns pred_and_data_paths and metric_input_paths
    - compute_inputs(): Computes metric inputs from pred/gt (default: no-op)
    - compute(): Computes metric from loaded data
    """
    name: str
    output_dir: str | None = None
    
    def get_paths(self, sample: dict, run_dir: str, data_base_dir: str) -> dict:
        """Return paths needed for this metric.
        
        Default implementation returns pred/gt paths. Override for metrics that
        need separate metric inputs (e.g., segmentations, jacobians).
        
        Returns:
            {"pred_and_data_paths": {...}, "metric_input_paths": {...}}
        """
        gt_path = Path(sample["image"])
        relative_path = gt_path.relative_to(Path(data_base_dir))
        pred_path = str(Path(run_dir) / "predictions" / relative_path)
        return {
            "pred_and_data_paths": {},
            "metric_input_paths": {"pred": pred_path, "gt": sample["image"]},
        }
    
    def compute_inputs(self, pred_and_data_paths: dict, metric_input_paths: dict, logger: Logger) -> None:
        """Compute metric input files from pred/gt files. Default: no-op."""
        pass
    
    @abstractmethod
    def compute(self, data: dict) -> dict:
        """Compute metric from loaded data and return {metric_name: value}."""


@register_metric
class MSE(Metric):
    name = "mse"
    
    def compute(self, data):
        return {"mse": mse(data["pred"], data["gt"]).item()}


@register_metric
class PSNR(Metric):
    name = "psnr"
    
    def compute(self, data):
        return {"psnr": psnr(data["pred"], data["gt"], data_range=1.0).item()}


@register_metric
class SSIM(Metric):
    name = "ssim"
    
    def compute(self, data):
        # For 3D: (1, H, W, D) -> (D, 1, H, W), treat depth slices as batch
        pred_ssim = data["pred"].permute(3, 0, 1, 2)
        gt_ssim = data["gt"].permute(3, 0, 1, 2)
        return {"ssim": ssim(pred_ssim, gt_ssim).item()}


@register_metric
class Dice(Metric):
    name = "dice"
    output_dir = "segmentations"
    
    def get_paths(self, sample, run_dir, data_base_dir):
        base = super().get_paths(sample, run_dir, data_base_dir)
        gt_path = Path(sample["image"]) 
        relative_path = gt_path.relative_to(Path(data_base_dir))
        stem = relative_path.stem.replace(".nii", "")
        seg_dir = Path(run_dir) / self.output_dir / relative_path.parent
        
        return {
            "pred_and_data_paths": base["metric_input_paths"],
            "metric_input_paths": {
                "pred_seg": str(seg_dir / f"{stem}_pred_seg.nii.gz"),
                "gt_seg": str(seg_dir / f"{stem}_gt_seg.nii.gz"),
            },
        }
    
    def compute_inputs(self, pred_and_data_paths, metric_input_paths, logger):
        logger.info("Computing segmentations (TODO: implement with external tool)")
        # TODO: Run segmentation on pred_and_data_paths["pred"] and pred_and_data_paths["gt"]
        # Save to metric_input_paths["pred_seg"] and metric_input_paths["gt_seg"]
    
    def compute(self, data):
        pred_seg = data["pred_seg"].long()
        gt_seg = data["gt_seg"].long()
        
        dice_scores = dice(
            pred_seg.unsqueeze(0),
            gt_seg.unsqueeze(0),
            num_classes=4,
            input_format="index",
            average="none",
        ).squeeze().tolist()
        
        return {
            "dice_bg": dice_scores[0],
            "dice_csf": dice_scores[1],
            "dice_gm": dice_scores[2],
            "dice_wm": dice_scores[3],
            "dice_mean": sum(dice_scores[1:]) / 3,
        }


@register_metric
class JacobianMAE(Metric):
    name = "jac_mae"
    output_dir = "jacobians"
    
    def get_paths(self, sample, run_dir, data_base_dir):
        base = super().get_paths(sample, run_dir, data_base_dir)
        gt_path = Path(sample["image"])
        relative_path = gt_path.relative_to(Path(data_base_dir))
        stem = relative_path.stem.replace(".nii", "")
        jac_dir = Path(run_dir) / self.output_dir / relative_path.parent
        
        return {
            "pred_and_data_paths": {
                **base["metric_input_paths"],
                "baseline": sample["baseline"],
            },
            "metric_input_paths": {
                "pred_jac": str(jac_dir / f"{stem}_pred_jac.nii.gz"),
                "gt_jac": str(jac_dir / f"{stem}_gt_jac.nii.gz"),
            },
        }
    
    def compute_inputs(self, pred_and_data_paths, metric_input_paths, logger):
        logger.info("Computing jacobians (TODO: implement with external tool)")
        # TODO: Run registration baseline->pred and baseline->gt
        # Compute jacobian determinants, save to metric_input_paths
    
    def compute(self, data):
        return {"jac_mae": mae(data["pred_jac"], data["gt_jac"]).item()}
