from argparse import Namespace
import subprocess
import os
import torch.distributed as dist

import pandas as pd
from monai.transforms import (
    LoadImaged,
    ClipIntensityPercentilesd,
    ScaleIntensityd,
    Compose,
)

def load_data(paths: dict, args: Namespace) -> dict:
    """Loads images with MONAI transforms, and CSVs with pandas.
    - Image keys: LoadImaged returns MetaTensor (torch.float32 by default)
    - "gt" key gets preprocessing: ClipIntensityPercentiles + ScaleIntensity
    - CSV keys (paths ending in .csv): loaded as pandas DataFrames
    """
    # Separate CSV paths from image paths
    csv_paths = {k: v for k, v in paths.items() if v.endswith(".csv")}
    image_paths = {k: v for k, v in paths.items() if not v.endswith(".csv")}
    
    # Load images with MONAI
    data = {}
    if image_paths:
        keys = list(image_paths.keys())
        transforms = [LoadImaged(keys=keys, ensure_channel_first=True)]
        if "gt" in keys:
            transforms.extend([
                ClipIntensityPercentilesd(keys=["gt"], lower=0.1, upper=99.9),
                ScaleIntensityd(keys=["gt"], minv=0.0, maxv=1.0),
            ])
        data = Compose(transforms)(image_paths)
        
        # Crop all images to the configured axial slice range
        # This throws away background voxels before computing any metric
        start, end = args.controlnet_infer["metrics_slice_range"]
        for k in keys:
            if hasattr(data[k], "shape") and len(data[k].shape) >= 4:
                data[k] = data[k][..., start:end].contiguous()
    
    # Load CSVs with pandas
    for key, path in csv_paths.items():
        data[key] = pd.read_csv(path)
    
    return data


def flatten_metric_input_paths(sample: dict, metrics: list) -> dict:
    """Flattens the metric_input_paths of all metrics in an entry of the datalist returned by get_eval_datalist().

    Example:
    - mse:
        - ...
        - metric_input_paths: {"gt": ..., "pred": ...}
    - dice:
        - ...
        - metric_input_paths: {"gt_seg": ..., "pred_seg": ...}
    
    The above becomes:
    `{"gt": ..., "pred": ..., "gt_seg": ..., "pred_seg": ...}`
    """
    paths = {}
    for metric in metrics:
        paths.update(sample[metric.name]["metric_input_paths"])
    return paths


def gather_results(results: list[dict]) -> list[dict]:
    results_list = [None] * dist.get_world_size()
    dist.all_gather_object(results_list, results)

    gathered = []
    for r in results_list:
        gathered.extend(r)

    return gathered


def run_apptainer_cmd(cmd: list[str], logger=None):
    """Runs `apptainer exec $NEURO_CONTAINER_PATH <cmd>`.
    
    Environment variables:
        NEURO_CONTAINER_PATH: Path to the apptainer/singularity container (required).
        APPTAINER_BINDPATH: Comma-separated paths to bind into container (optional).
    """
    container_path = os.getenv("NEURO_CONTAINER_PATH")
    if not container_path:
        raise EnvironmentError(
            "NEURO_CONTAINER_PATH environment variable is not set. "
            "See README for container installation."
        )
    
    full_cmd = ["apptainer", "exec", "--env", "CUDA_VISIBLE_DEVICES=0"]
    
    # Add bind paths if specified
    bind_path = os.getenv("APPTAINER_BINDPATH")
    if bind_path:
        full_cmd.extend(["--bind", bind_path])
    
    full_cmd.extend([container_path] + cmd)
    
    if logger:
        logger.info(f"Running: {' '.join(full_cmd)}")
    
    result = subprocess.run(full_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        error_msg = f"Command failed with code {result.returncode}\nstdout: {result.stdout}\nstderr: {result.stderr}"
        if logger:
            logger.error(error_msg)
        raise subprocess.CalledProcessError(result.returncode, full_cmd, result.stdout, result.stderr)