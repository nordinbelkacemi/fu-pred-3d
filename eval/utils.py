import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from monai.transforms import (
    LoadImaged,
    ClipIntensityPercentilesd,
    ScaleIntensityd,
    EnsureTyped,
    Compose,
)

def load_data(paths: dict) -> dict:
    """Load all files with MONAI transforms.
    
    - All keys loaded as float32
    - "gt" key gets preprocessing: ClipIntensityPercentiles + ScaleIntensity
    
    Args:
        paths: Dict mapping key -> file path
        
    Returns:
        Dict mapping key -> loaded tensor
    """
    keys = list(paths.keys())
    
    transforms = [
        LoadImaged(keys=keys, ensure_channel_first=True),
    ]

    if "gt" in keys:
        transforms.extend([
            ClipIntensityPercentilesd(keys=["gt"], lower=0.1, upper=99.9),
            ScaleIntensityd(keys=["gt"], minv=0.0, maxv=1.0),
        ])
    
    transforms.append(EnsureTyped(keys=keys, dtype=torch.float32))
    
    loader = Compose(transforms)
    return loader(paths)


def flatten_metric_paths(sample: dict, metrics: list) -> dict:
    """Flatten nested metric_input_paths into a single dict.
    
    Args:
        sample: Eval datalist sample with nested metric paths
        metrics: List of Metric instances
        
    Returns:
        Flat dict with all metric_input_paths merged
    """
    paths = {}
    for metric in metrics:
        paths.update(sample[metric.name]["metric_input_paths"])
    return paths


def gather_results(results: list[dict]) -> list[dict]:
    results_list = [None] * dist.get_world_size()
    dist.all_gather_object(results_list, results)

    results = []
    for results in results_list:
        results.extend(results)

    return results