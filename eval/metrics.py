from __future__ import annotations
from abc import ABC, abstractmethod
from logging import Logger
from pathlib import Path
from typing import ClassVar

from eval.utils import run_apptainer_cmd

from torchmetrics.functional import (
    mean_squared_error as mse,
    mean_absolute_error as mae,
)
from torchmetrics.functional.image import (
    peak_signal_noise_ratio as psnr,
    structural_similarity_index_measure as ssim,
)
from torchmetrics.functional.segmentation import dice_score as dice


class Metric(ABC):
    """Base class for metrics.
    
    Each metric defines:
    - name: Identifier used in config (e.g., "mse", "dice")
    - output_dir: Subdirectory for computed files (e.g., "segmentations")
    - get_paths(): Returns pred_and_data_paths and metric_input_paths
    - compute_inputs(): Computes metric inputs from pred/gt (default: no-op)
    - compute(): Computes metric from loaded data
    
    Subclasses are automatically registered via __init_subclass__.
    """
    _registry: ClassVar[dict[str, type[Metric]]] = {}
    
    name: str
    output_dir: str | None = None
    
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "name"):
            Metric._registry[cls.name] = cls
    
    @classmethod
    def get(cls, name: str) -> type[Metric]:
        """Get a registered metric class by name."""
        return cls._registry[name]
    
    def get_paths(self, sample: dict, run_dir: str, data_base_dir: str) -> dict:
        """Return paths needed for this metric:
        `{"pred_and_data_paths": {...}, "metric_input_paths": {...}}`
        where `pred_and_data_paths` are paths to files needed to compute the `metric_input_paths`.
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


class MSE(Metric):
    name = "mse"
    
    def compute(self, data):
        return {"mse": mse(data["pred"], data["gt"]).item()}


class PSNR(Metric):
    name = "psnr"
    
    def compute(self, data):
        return {"psnr": psnr(data["pred"], data["gt"], data_range=1.0).item()}


class SSIM(Metric):
    name = "ssim"
    
    def compute(self, data):
        # For 3D: (1, H, W, D) -> (D, 1, H, W), treat depth slices as batch
        pred_ssim = data["pred"].permute(3, 0, 1, 2)
        gt_ssim = data["gt"].permute(3, 0, 1, 2)
        return {"ssim": ssim(pred_ssim, gt_ssim).item()}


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
        """Run FSL FAST segmentation on pred and gt images."""
        for input_key, output_key in [("pred", "pred_seg"), ("gt", "gt_seg")]:
            input_path = pred_and_data_paths[input_key]
            output_path = Path(metric_input_paths[output_key])
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            basename = str(output_path).replace("_seg.nii.gz", "")
            cmd = ["fast", "-o", basename, input_path]
            run_apptainer_cmd(cmd, logger)
            logger.info(f"Saved {output_key} to {output_path}")
    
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

    def _compute_inputs_1(self, pred_and_data_paths, metric_input_paths, logger):
        baseline_path = pred_and_data_paths["baseline"]
        for input_key, output_key in [("pred", "pred_jac"), ("gt", "gt_jac")]:
            input_path = pred_and_data_paths[input_key]
            output_path = Path(metric_input_paths[output_key])
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # mri_synthmorph -t 02_to_00.mgz --threads 10 COIM0027_FU00_T1_skullstrip.nii.gz COIM0027_FU02_T1_skullstrip.nii.gz
            # mri_convert 02_to_00.nii.gz 02_to_00.mgz
            # mri_jacobian -l 02_to_00.mgz COIM0027_FU00_T1_skullstrip.nii.gz  02_to_00_logJac.mgz
            # mri_convert 02_to_00_logJac.mgz 02_to_00_logJac.nii.gz
            cmds = [
                ["mri_synthmorph", "-t", output_path.with_suffix(".mgz"), "--threads", "10", baseline_path, "--mov", input_path],
                ["mri_convert", output_path, output_path.with_suffix(".mgz")],
                ["mri_jacobian", output_path.with_suffix(".mgz"), input_path, output_path.with_suffix("_jac.mgz")],
                ["mri_convert", output_path.with_suffix("_logJac.mgz"), output_path],
            ]
            run_apptainer_cmd(cmds, logger)
    
    def compute_inputs(self, pred_and_data_paths, metric_input_paths, logger):
        logger.info("Computing jacobians (TODO: implement with external tool)")
        # TODO: Run registration baseline->pred and baseline->gt
        # Compute jacobian determinants, save to metric_input_paths
    
    def compute(self, data):
        return {"jac_mae": mae(data["pred_jac"], data["gt_jac"]).item()}
