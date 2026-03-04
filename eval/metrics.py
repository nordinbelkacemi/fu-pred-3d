from __future__ import annotations
from abc import ABC, abstractmethod
from logging import Logger
from pathlib import Path
from typing import ClassVar

import nibabel as nib
import numpy as np
import torch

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





def ensure_masked(input_path: str, mask_path: str, output_path: str, logger: Logger) -> None:
    """Create masked version of input if it doesn't exist."""
    if Path(output_path).exists():
        logger.info(f"Masked file exists: {output_path}")
        return
    
    img = nib.load(input_path)
    mask = nib.load(mask_path)
    
    masked_data = img.get_fdata() * (mask.get_fdata() > 0)
    masked_img = nib.Nifti1Image(masked_data.astype(np.float32), img.affine)
    
    nib.save(masked_img, output_path)
    logger.info(f"Saved masked image: {output_path}")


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
    def compute(self, data: dict, transforms: dict) -> dict:
        """Compute metric from loaded data and return {metric_name: value}."""


class MSE(Metric):
    name = "mse"
    
    def compute(self, data, transforms):
        pred_3d = transforms["3d"](data["pred"])
        gt_3d = transforms["3d"](data["gt"])
        val_3d = mse(pred_3d, gt_3d).item()
        
        pred_2d = transforms["2d"](data["pred"])
        gt_2d = transforms["2d"](data["gt"])
        val_2d = mse(pred_2d, gt_2d).item()
        
        return {"mse_2d": val_2d, "mse_3d": val_3d}


class PSNR(Metric):
    name = "psnr"
    
    def compute(self, data, transforms):
        pred_3d = transforms["3d"](data["pred"])
        gt_3d = transforms["3d"](data["gt"])
        val_3d = psnr(pred_3d, gt_3d, data_range=1.0).item()
        
        pred_2d = transforms["2d"](data["pred"])
        gt_2d = transforms["2d"](data["gt"])
        val_2d = psnr(pred_2d, gt_2d, data_range=1.0).item()
        
        return {"psnr_2d": val_2d, "psnr_3d": val_3d}


class SSIM(Metric):
    name = "ssim"
    
    def compute(self, data, transforms):
        device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        
        # --- 3D SSIM ---
        # We need (1, 1, H, W, D) for real True 3D SSIM.
        # data["pred"] is usually (1, H, W, D), so we add the batch dimension.
        pred_3d_tf = transforms["3d"](data["pred"])
        gt_3d_tf = transforms["3d"](data["gt"])
        
        pred_3d = pred_3d_tf.unsqueeze(0).to(device)
        gt_3d = gt_3d_tf.unsqueeze(0).to(device)
        
        with torch.inference_mode():
            val_3d = ssim(pred_3d, gt_3d).item()
            
        # --- 2D SSIM ---
        # Crop to 2D model dimensions
        pred_2d = transforms["2d"](data["pred"])
        gt_2d = transforms["2d"](data["gt"])

        # For 2D: (1, H, W, D) -> (D, 1, H, W), treat depth slices as batch
        pred_2d = pred_2d.permute(3, 0, 1, 2).to(device)
        gt_2d = gt_2d.permute(3, 0, 1, 2).to(device)
        
        with torch.inference_mode():
            val_2d = ssim(pred_2d, gt_2d).item()
            
        return {"ssim_2d": val_2d, "ssim_3d": val_3d}


class Dice(Metric):
    name = "dice"
    output_dir = "segmentations"
    
    def get_paths(self, sample, run_dir, data_base_dir):
        base = super().get_paths(sample, run_dir, data_base_dir)
        gt_path = Path(sample["image"]) 
        relative_path = gt_path.relative_to(Path(data_base_dir))
        stem = relative_path.stem.replace(".nii", "")
        seg_dir = Path(run_dir) / self.output_dir / relative_path.parent
        pred_dir = Path(run_dir) / "predictions" / relative_path.parent
        
        return {
            "pred_and_data_paths": {
                **base["metric_input_paths"],
                "brain_mask": sample["brain_mask"],
                "pred_masked": str(pred_dir / f"{stem}_masked.nii.gz"),
            },
            "metric_input_paths": {
                "pred_seg": str(seg_dir / f"{stem}_pred_seg.nii.gz"),
                "gt_seg": str(seg_dir / f"{stem}_gt_seg.nii.gz"),
            },
        }
    
    def compute_inputs(self, pred_and_data_paths, metric_input_paths, logger):
        """Create masked pred if needed, then run FSL FAST segmentation."""
        seg_dir = Path(metric_input_paths["pred_seg"]).parent
        seg_dir.mkdir(parents=True, exist_ok=True)
        
        # Create masked prediction if it doesn't exist
        ensure_masked(
            pred_and_data_paths["pred"],
            pred_and_data_paths["brain_mask"],
            pred_and_data_paths["pred_masked"],
            logger,
        )
        
        # Run FAST on masked pred and gt
        inputs = {
            "pred": pred_and_data_paths["pred_masked"],
            "gt": pred_and_data_paths["gt"],
        }
        for key in ["pred", "gt"]:
            output_path = metric_input_paths[f"{key}_seg"]
            basename = output_path.replace("_seg.nii.gz", "")
            run_apptainer_cmd(["fast", "-o", basename, inputs[key]], logger)
            logger.info(f"Saved {key}_seg to {output_path}")
    
    def compute(self, data, transforms):
        pred_seg = transforms["3d"](data["pred_seg"]).long()
        gt_seg = transforms["3d"](data["gt_seg"]).long()
        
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
    """Jacobian MAE: MAE between Jacobian determinants of baseline→pred and baseline→gt registrations."""
    name = "jac_mae"
    output_dir = "jacobians"
    
    def get_paths(self, sample, run_dir, data_base_dir):
        base = super().get_paths(sample, run_dir, data_base_dir)
        gt_path = Path(sample["image"])
        relative_path = gt_path.relative_to(Path(data_base_dir))
        stem = relative_path.stem.replace(".nii", "")
        jac_dir = Path(run_dir) / self.output_dir / relative_path.parent
        pred_dir = Path(run_dir) / "predictions" / relative_path.parent
        
        return {
            "pred_and_data_paths": {
                **base["metric_input_paths"],
                "baseline": sample["baseline"],
                "brain_mask": sample["brain_mask"],
                "pred_masked": str(pred_dir / f"{stem}_masked.nii.gz"),
            },
            "metric_input_paths": {
                "pred_jac": str(jac_dir / f"{stem}_pred_jac.nii.gz"),
                "gt_jac": str(jac_dir / f"{stem}_gt_jac.nii.gz"),
            },
        }
    
    def compute_inputs(self, pred_and_data_paths, metric_input_paths, logger):
        """Create masked pred if needed, then run registration and compute Jacobians."""
        # Check if both jacobians already exist
        if Path(metric_input_paths["pred_jac"]).exists() and Path(metric_input_paths["gt_jac"]).exists():
            logger.info(f"Jacobians already exist, skipping computation")
            return
        
        baseline = pred_and_data_paths["baseline"]
        jac_dir = Path(metric_input_paths["pred_jac"]).parent
        jac_dir.mkdir(parents=True, exist_ok=True)
        
        # Create masked prediction if it doesn't exist
        ensure_masked(
            pred_and_data_paths["pred"],
            pred_and_data_paths["brain_mask"],
            pred_and_data_paths["pred_masked"],
            logger,
        )
        
        stem = Path(metric_input_paths["pred_jac"]).stem.replace("_pred_jac", "")
        
        # Use masked pred and gt for registration
        inputs = {
            "pred": pred_and_data_paths["pred_masked"],
            "gt": pred_and_data_paths["gt"],
        }
        for key in ["pred", "gt"]:
            jac_path = metric_input_paths[f"{key}_jac"]
            disp_path = str(jac_dir / f"{stem}_{key}_d.nii.gz")
            
            cmds = [
                ["mri_synthmorph", "-t", disp_path, "--threads", "10", baseline, inputs[key]],
                ["CreateJacobianDeterminantImage", "3", disp_path, jac_path, "1"],
                ["fslcpgeom", baseline, jac_path, "-d"],
            ]
            for cmd in cmds:
                run_apptainer_cmd(cmd, logger)
            
            # Save as float32
            jac_img = nib.load(jac_path)
            nib.save(nib.Nifti1Image(jac_img.get_fdata().astype(np.float32), jac_img.affine), jac_path)
            
            # Remove displacement field
            Path(disp_path).unlink(missing_ok=True)
            logger.info(f"Saved {key}_jac to {jac_path} (float32), removed displacement field")
    
    def compute(self, data, transforms):
        pred_jac = transforms["3d"](data["pred_jac"])
        gt_jac = transforms["3d"](data["gt_jac"])
        return {"jac_mae": mae(pred_jac, gt_jac).item()}


class HippocampusVolume(Metric):
    """Hippocampus volumes from SynthSeg for predicted and ground-truth scans.
    
    Runs mri_synthseg on pred and gt to obtain per-region volume CSVs.
    Returns left and right hippocampus volumes for both pred and gt.
    """
    name = "hippo_vol"
    output_dir = "segmentations"

    def get_paths(self, sample, run_dir, data_base_dir):
        base = super().get_paths(sample, run_dir, data_base_dir)
        gt_path = Path(sample["image"])
        relative_path = gt_path.relative_to(Path(data_base_dir))
        stem = relative_path.stem.replace(".nii", "")
        seg_dir = Path(run_dir) / self.output_dir / relative_path.parent
        patient_id = relative_path.parts[0]
        patient_dir = Path(run_dir) / self.output_dir / patient_id

        return {
            "pred_and_data_paths": {
                **base["metric_input_paths"],
                "baseline": sample["baseline"],
                "pred_synthseg": str(seg_dir / f"{stem}_pred_synthseg.nii.gz"),
                "gt_synthseg": str(seg_dir / f"{stem}_gt_synthseg.nii.gz"),
                "baseline_synthseg": str(patient_dir / f"{patient_id}_baseline_synthseg.nii.gz"),
            },
            "metric_input_paths": {
                "pred_vol_csv": str(seg_dir / f"{stem}_pred_synthseg.csv"),
                "gt_vol_csv": str(seg_dir / f"{stem}_gt_synthseg.csv"),
                "baseline_vol_csv": str(patient_dir / f"{patient_id}_baseline_synthseg.csv"),
            },
        }

    def compute_inputs(self, pred_and_data_paths, metric_input_paths, logger):
        """Run mri_synthseg on pred and gt and baseline to produce segmentation NIfTIs and volume CSVs."""
        inputs = {
            "pred": pred_and_data_paths["pred"],
            "gt": pred_and_data_paths["gt"],
            "baseline": pred_and_data_paths["baseline"],
        }
        for key in ["pred", "gt", "baseline"]:
            seg_path = pred_and_data_paths[f"{key}_synthseg"]
            vol_csv = metric_input_paths[f"{key}_vol_csv"]

            Path(seg_path).parent.mkdir(parents=True, exist_ok=True)

            if Path(seg_path).exists() and Path(vol_csv).exists():
                logger.info(f"SynthSeg outputs exist for {key}, skipping")
                continue

            run_apptainer_cmd(
                [
                    "mri_synthseg",
                    "--i", inputs[key],
                    "--o", seg_path,
                    "--threads", "4",
                    "--parc",
                    "--robust",
                    "--vol", vol_csv,
                ],
                logger,
            )
            logger.info(f"Saved {key} synthseg to {seg_path} and volumes to {vol_csv}")

        # Baseline specific processing
        patient_dir = Path(pred_and_data_paths["baseline_synthseg"]).parent
        left_txt = patient_dir / "hippo-vol-left.txt"
        right_txt = patient_dir / "hippo-vol-right.txt"

        if not (left_txt.exists() and right_txt.exists()):
            import pandas as pd
            df = pd.read_csv(metric_input_paths["baseline_vol_csv"])
            left_txt.write_text(str(df["left hippocampus"].iloc[0]))
            right_txt.write_text(str(df["right hippocampus"].iloc[0]))
            logger.info(f"Saved baseline hippocampus volumes to {patient_dir}")

    def compute(self, data, transforms):
        """Return left and right hippocampus volumes for pred and gt."""
        pred_vol = data["pred_vol_csv"]
        gt_vol = data["gt_vol_csv"]

        return {
            "hippo_vol_left_pred": pred_vol["left hippocampus"].iloc[0],
            "hippo_vol_left_gt": gt_vol["left hippocampus"].iloc[0],
            "hippo_vol_right_pred": pred_vol["right hippocampus"].iloc[0],
            "hippo_vol_right_gt": gt_vol["right hippocampus"].iloc[0],
        }
