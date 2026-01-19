import torch.distributed as dist

from monai.transforms import (
    LoadImaged,
    ClipIntensityPercentilesd,
    ScaleIntensityd,
    Compose,
)

def load_data(paths: dict) -> dict:
    """Loads images with MONAI transforms.
    - LoadImaged returns MetaTensor (torch.float32 by default)
    - "gt" key gets preprocessing: ClipIntensityPercentiles + ScaleIntensity
    """
    keys = list(paths.keys())
    
    transforms = [LoadImaged(keys=keys, ensure_channel_first=True)]

    if "gt" in keys:
        transforms.extend([
            ClipIntensityPercentilesd(keys=["gt"], lower=0.1, upper=99.9),
            ScaleIntensityd(keys=["gt"], minv=0.0, maxv=1.0),
        ])
    
    return Compose(transforms)(paths)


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