import json
import math
import os
from argparse import Namespace
from typing import Any
from datetime import datetime
import wandb
from pathlib import Path
from typing import Callable
import nibabel as nib

import numpy as np
import torch
import torch.distributed as dist
from monai.bundle import ConfigParser
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel

def unwrap_ddp(model: torch.nn.Module) -> torch.nn.Module:
    """
    Unwrap a model from DistributedDataParallel if wrapped.
    
    Args:
        model: A PyTorch model, possibly wrapped in DDP.
        
    Returns:
        The underlying model without DDP wrapper.
    """
    if isinstance(model, DistributedDataParallel):
        return model.module
    return model


def define_instance(args: Namespace, instance_def_key: str) -> Any:
    """
    Define and instantiate an object based on the provided arguments and instance definition key.

    This function uses a ConfigParser to parse the arguments and instantiate an object
    defined by the instance_def_key.

    Args:
        args: An object containing the arguments to be parsed.
        instance_def_key (str): The key used to retrieve the instance definition from the parsed content.

    Returns:
        The instantiated object as defined by the instance_def_key in the parsed configuration.
    """
    parser = ConfigParser(vars(args))
    parser.parse(True)
    return parser.get_parsed_content(instance_def_key, instantiate=True)


# def add_data_dir2path(list_files: list, data_dir: str) -> tuple[list, list]:
#     """
#     Read a list of data dictionary.

#     Args:
#         list_files (list): input data to load and transform to generate dataset for model.
#         data_dir (str): directory of files.

#     Returns:
#         tuple[list, list, list]: A tuple of three arrays (training, validation, test).
#     """
#     new_list_files = copy.deepcopy(list_files)
#     lists = {"train": [], "val": [], "test": []}
#     for d in new_list_files:
#         d["image"] = os.path.join(data_dir, d["image"])
#         d["baseline"] = os.path.join(data_dir, d["baseline"])
#         d["dose"] = os.path.join(data_dir, d["dose"])

#         lists[d["fold"]].append(copy.deepcopy(d))

#     return tuple(lists.values())


# def prepare_maisi_controlnet_json_dataloader(
#     json_datalist_path: list | str,
#     data_base_dir: list | str,
#     dim: Sequence[int],
#     logger: logging.Logger,
#     batch_size: int = 1,
#     cache_rate: float = 0.0,
#     rank: int = 0,
#     world_size: int = 1,
# ) -> tuple[DataLoader, DataLoader, DataLoader]:
#     """
#     Prepare dataloaders for training and validation.

#     Args:
#         json_datalist_path (list | str): the name of JSON files listing the data.
#         data_base_dir (list | str): directory of files.
#         dim (Sequence[int]): image dimensions
#         batch_size (int, optional): how many samples per batch to load . Defaults to 1.
#         fold (str, optional): fold index for cross validation. Defaults to 0.
#         cache_rate (float, optional): percentage of cached data in total. Defaults to 0.0.
#         rank (int, optional): rank of the current process. Defaults to 0.
#         world_size (int, optional): number of processes participating in the job. Defaults to 1.

#     Returns:
#         tuple[DataLoader, DataLoader, DataLoader]:  A tuple of three dataloaders (training, validation, test).
#     """
#     use_ddp = world_size > 1
#     embedded_baseline = False
#     if isinstance(json_datalist, list):
#         assert isinstance(data_base_dir, list)
#         list_train = []
#         list_valid = []
#         list_test = []
#         for data_list, data_root in zip(json_datalist, data_base_dir):
#             with open(data_list, "r") as f:
#                 json_data = json.load(f)["training"]
#             train, val, test = add_data_dir2path(json_data, data_root)
#             list_train += train
#             list_valid += val
#             list_test += test
#     else:
#         with open(json_datalist, "r") as f:
#             json_data = json.load(f)["training"]
#             if "_emb.nii.gz" in json_data[0]["baseline"]:
#                 embedded_baseline = True
#         list_train, list_valid, list_test = add_data_dir2path(json_data, data_base_dir)

#     unet_dim = tuple(round_number_up(d) for d in dim)
#     common_transform = [
#         LoadImaged(keys=["image", "baseline", "dose"], image_only=True, ensure_channel_first=True),
#         ResizeWithPadOrCropd(keys=["baseline", "dose"] if not embedded_baseline else ["dose"], spatial_size=unet_dim),
#         Lambdad(keys="top_region_index", func=lambda x: torch.FloatTensor(x), allow_missing_keys=True),
#         Lambdad(keys="bottom_region_index", func=lambda x: torch.FloatTensor(x), allow_missing_keys=True),
#         Lambdad(keys="spacing", func=lambda x: torch.FloatTensor(x)),
#         Lambdad(
#             keys=["top_region_index", "bottom_region_index", "spacing"], func=lambda x: x * 1e2, allow_missing_keys=True
#         ),
#     ]
#     train_transforms, val_transforms, test_transforms = Compose(common_transform), Compose(common_transform), Compose(common_transform)

#     train_loader = None

#     if use_ddp:
#         list_train = partition_dataset(
#             data=list_train,
#             shuffle=True,
#             num_partitions=world_size,
#             even_divisible=True,
#         )[rank]
#         list_valid = partition_dataset(
#             data=list_valid,
#             shuffle=True,
#             num_partitions=world_size,
#             even_divisible=False,
#         )[rank]
#         list_test = partition_dataset(
#             data=list_test,
#             shuffle=True,
#             num_partitions=world_size,
#             even_divisible=False,
#         )[rank]

#     train_ds = CacheDataset(data=list_train, transform=train_transforms, cache_rate=cache_rate, num_workers=8)
#     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)
        
#     val_ds = CacheDataset(data=list_valid, transform=val_transforms, cache_rate=cache_rate, num_workers=8)
#     val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=False)
    
#     test_ds = CacheDataset(data=list_test, transform=test_transforms, cache_rate=cache_rate, num_workers=8)
#     test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=False)
    
#     json_datalist_filename = os.path.basename(json_datalist_path)
#     stats_file_path = os.path.join(data_base_dir, json_datalist_filename.replace(".json", "_stats.json"))
#     if os.path.exists(stats_file_path):
#         logger.info(f"Loading stats from {stats_file_path}")
#         with open(stats_file_path, "r") as f:
#             stats = json.load(f)
#     else:
#         stats = compute_mean_and_std(train_loader, keys=["baseline", "dose"] if not embedded_baseline else ["dose"], logger=logger)
#         with open(stats_file_path, "w") as f:
#             json.dump(stats, f)

#     conditions_to_normalize = ["baseline", "dose"] if not embedded_baseline else ["dose"]
#     for condition in conditions_to_normalize:
#         mean, std = stats[condition]["mean"], stats[condition]["std"]
#         logger.info(f"{condition} stats: mean={mean:.4f}, std={std:.4f}")

#         for dataloader in [train_loader, val_loader, test_loader]:
#             transforms = list(dataloader.dataset.transform.transforms)
#             transforms.append(Lambdad(keys=[condition], func=lambda x: (x - mean) / std))
#             dataloader.dataset.transform = Compose(transforms)

#     return train_loader, val_loader, test_loader


def dynamic_infer(inferer, model, images):
    """
    Perform dynamic inference using a model and an inferer, typically a monai SlidingWindowInferer.

    This function determines whether to use the model directly or to use the provided inferer
    (such as a sliding window inferer) based on the size of the input images.

    Args:
        inferer: An inference object, typically a monai SlidingWindowInferer, which handles patch-based inference.
        model (torch.nn.Module): The model used for inference.
        images (torch.Tensor): The input images for inference, shape [N,C,H,W,D] or [N,C,H,W].

    Returns:
        torch.Tensor: The output from the model or the inferer, depending on the input size.
    """
    if torch.numel(images[0:1, 0:1, ...]) <= math.prod(inferer.roi_size):
        return model(images)
    else:
        # Extract the spatial dimensions from the images tensor (H, W, D)
        spatial_dims = images.shape[2:]
        orig_roi = inferer.roi_size

        # Check that roi has the same number of dimensions as spatial_dims
        if len(orig_roi) != len(spatial_dims):
            raise ValueError(f"ROI length ({len(orig_roi)}) does not match spatial dimensions ({len(spatial_dims)}).")

        # Iterate and adjust each ROI dimension
        adjusted_roi = [min(roi_dim, img_dim) for roi_dim, img_dim in zip(orig_roi, spatial_dims)]
        inferer.roi_size = adjusted_roi
        output = inferer(network=model, inputs=images)
        inferer.roi_size = orig_roi
        return output


# def round_number_up(number: int, base_number: int = 32) -> int:
#     """
#     Round the number up to the nearest multiple of the base number, with a minimum value of the base number.

#     Args:
#         number (int): Number to be rounded.
#         base_number (int): Number to be common divisor.

#     Returns:
#         int: Rounded number.
#     """
#     new_number = max(np.ceil(float(number) / float(base_number)), 1.0) * float(base_number)
#     return int(new_number)


# def compute_mean_and_std(dataloader: DataLoader, keys: Sequence[str], device: torch.device, logger: logging.Logger) -> dict[str, dict[str, float]]:
#     """Calculate mean and std for 3D images without loading all data at once.
    
#     Uses a two-pass algorithm: first pass computes mean, second pass computes std.
#     Supports distributed training via all_reduce.
    
#     Args:
#         dataloader: DataLoader to iterate over.
#         keys: Keys in the batch dict to compute stats for.
#         device: Device to run computations on.
#         logger: Logger instance.
        
#     Returns:
#         Dict mapping keys to {"mean": float, "std": float}.
#     """
    
#     # Initialize accumulators for each key
#     sums = {key: torch.tensor(0.0, device=device) for key in keys}
#     squared_diff_sums = {key: torch.tensor(0.0, device=device) for key in keys}
#     pixel_counts = {key: torch.tensor(0, dtype=torch.int64, device=device) for key in keys}
    
#     # First pass: calculate mean
#     for i, batch in enumerate(dataloader):
#         logger.info(f"Computing mean, step {i + 1}/{len(dataloader)}")
#         for key in keys:
#             data = batch[key].to(device)  # [B, C, H, W, D]
#             sums[key] += torch.sum(data)
#             pixel_counts[key] += data.numel()
    
#     if dist.is_initialized():
#         for key in keys:
#             dist.all_reduce(sums[key], op=dist.ReduceOp.SUM)
#             dist.all_reduce(pixel_counts[key], op=dist.ReduceOp.SUM)
    
#     means = {key: (sums[key] / pixel_counts[key]).item() for key in keys}
    
#     # Second pass: calculate std
#     for i, batch in enumerate(dataloader):
#         logger.info(f"Computing std, step {i + 1}/{len(dataloader)}")
#         for key in keys:
#             data = batch[key].to(device)
#             squared_diff_sums[key] += torch.sum((data - means[key])**2)
    
#     if dist.is_initialized():
#         for key in keys:
#             dist.all_reduce(squared_diff_sums[key], op=dist.ReduceOp.SUM)
    
#     stds = {key: math.sqrt((squared_diff_sums[key] / pixel_counts[key]).item()) for key in keys}
    
#     return {key: {"mean": means[key], "std": stds[key]} for key in keys}

# def compute_and_save_jacobians(logger, pred_paths, data_base_dir, out_dir, save_column_plots=False):
#     os.makedirs(out_dir, exist_ok=True)

#     def run_cmd(cmd):
#         try:
#             subprocess.run(cmd, check=True, capture_output=True, text=True)
#         except subprocess.CalledProcessError as e:
#             logger.info(f"Error running command: {e}")
#             logger.info(f"Return code: {e.returncode}")
#             logger.info(f"Command: {' '.join(cmd)}")
#             logger.info(f"Stderr: {e.stderr}")
#             logger.info(f"Stdout: {e.stdout}")
#             exit(1)
    
#     for pred_path in pred_paths:
#         baseline_path, _, gt_path = get_baseline_dose_gt_paths(pred_path, data_base_dir)
#         tv_mask_path = baseline_path.replace("T1_skullstrip.nii.gz", "tv_mask_skullstrip.nii.gz")
#         i, j, k = get_roi_mask_center_indices(tv_mask_path)

#         jacobian_paths = {}

#         for jacobian_type, fu_path in {"Real Follow-Up": gt_path, "Predicted Follow-Up": pred_path}.items():
#             file_name = os.path.basename(fu_path)

#             fu_dmap_file_name = file_name.replace(".nii.gz", "_dmap.nii.gz")
#             fu_dmap_path = f"{out_dir}/{fu_dmap_file_name}"

#             fu_jacobian_path = fu_dmap_path.replace("_dmap.nii.gz", "_jac.nii.gz")
#             jacobian_paths[jacobian_type] = fu_jacobian_path

#             # Check if jacobian file already exists
#             if os.path.exists(fu_jacobian_path):
#                 logger.info(f"{jacobian_type} jacobian file already exists: {fu_jacobian_path}")
#                 continue

#             logger.info(f"Computing {jacobian_type} deformation map")
#             start_time = time.time()
#             run_cmd([
#                 "apptainer", "exec", "synthmorph.sif", "mri_synthmorph", "-t",
#                 fu_dmap_path,
#                 baseline_path,
#                 fu_path,
#             ])
#             logger.info(f"Deformation map computed in {time.time() - start_time:.2f} seconds")

#             # compute jacobian determinants: CreateJacobianDeterminantImage 3 00_to_08.nii.gz 00_to_08_jac.nii.gz 1
#             logger.info(f"Computing {jacobian_type} jacobian determinants")
#             start_time = time.time()
#             run_cmd(["CreateJacobianDeterminantImage", "3", fu_dmap_path, fu_jacobian_path])
#             logger.info(f"Jacobian determinants computed in {time.time() - start_time:.2f} seconds")

#             # fix headers
#             logger.info(f"Fixing headers")
#             run_cmd(["fslcpgeom", baseline_path, fu_jacobian_path, "-d"])

#             # clean up dmap (don't need it anymore)
#             os.remove(fu_dmap_path)
        
#         # plot jacobians
#         if save_column_plots:
#             for view, idx in zip(["coronal", "sagittal", "axial"], [i, j, k]):
#                 plot_output_path = f"{out_dir}/{os.path.basename(pred_path).replace('_pred.nii.gz', '_jacobians.png')}"
#                 plot_output_path = plot_output_path.replace(".png", f"_{view}.png")   # middle slice
#                 plot_output_path_t = plot_output_path.replace(".png", "_t.png")       # tumor slice
#                 vmin, vmax = 0.2, 1.8

#                 # middle slice
#                 plot_nifti_columns(
#                     nifti_paths_dict=jacobian_paths,
#                     vmin_vmax=((0.2, 1.8), (0.2, 1.8)),
#                     output_path=plot_output_path,
#                     slice_indices={view: None},
#                     font_size=18,
#                     cmap="jet",
#                     colorbar=True,
#                     background="white",
#                 )

#                 # tumor slice
#                 plot_nifti_columns(
#                     nifti_paths_dict=jacobian_paths,
#                     vmin_vmax=((0.2, 1.8), (0.2, 1.8)),
#                     output_path=plot_output_path_t,
#                     slice_indices={view: idx},
#                     font_size=18,
#                     cmap="jet",
#                     colorbar=True,
#                     background="white",
#                 )


def add_timestamp(run_name: str | None = None) -> str:
    """Add a timestamp prefix to a run name.
    
    Args:
        run_name: Optional user-provided run name.
        
    Returns:
        A string like '20231231_120000_myrun' or just '20231231_120000' if no run_name provided.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{timestamp}_{run_name}" if run_name else timestamp


def setup_wandb_run(project_name: str, run_name: str, config: Namespace) -> wandb.Run:
    """Initialize a wandb run with the given name.
    
    Args:
        project_name: Wandb project name.
        run_name: The complete run name.
        config: Configuration to log.
        
    Returns:
        The initialized wandb Run object.
    """
    run = wandb.init(
        project=project_name,
        name=run_name,
        config=config,
    )
    run.config.update(config)

    return run


def save_checkpoint(model: torch.nn.Module, output_path: Path) -> None:
    """Save a model checkpoint.
    
    Args:
        model: Model to save (handles DDP automatically).
        output_path: Full path to save checkpoint to.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = model.module.state_dict() if dist.is_initialized() else model.state_dict()
    torch.save(state_dict, output_path)


def save_config(args: Namespace, run_dir: Path) -> None:
    """Save configuration to run directory as config.json.
    
    Args:
        args: Configuration namespace.
        run_dir: Run directory to save config to.
    """
    config_path = run_dir / "config.json"
    config_dict = {}
    for key, value in vars(args).items():
        try:
            json.dumps(value)  # Check if JSON serializable
            config_dict[key] = value
        except (TypeError, ValueError):
            config_dict[key] = str(value)
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2)


def run_dist(f: Callable, args: Namespace):
    if dist.is_torchelastic_launched():
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank = 0
        local_rank = 0

    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    
    f(args, rank, device)

    if dist.is_initialized():
        dist.destroy_process_group()


def get_roi_mask(roi_mask_path: str, dim: tuple[int, int, int]) -> Tensor:
    if Path(roi_mask_path).exists():
        return torch.from_numpy(nib.load(roi_mask_path).get_fdata()).to(torch.float)
    else:
        return torch.ones((1, 1, *dim))


def save_image(data: np.ndarray, output_path: str, affine: np.ndarray = np.eye(4)) -> None:
    """
    Save the generated synthetic image to a file.

    Args:
        data (np.ndarray): Synthetic image data.
        output_path (str): Path to save the output image.
    """
    new_image = nib.Nifti1Image(data.astype(np.float32), affine=affine)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(new_image, output_path)


class ReconModel(torch.nn.Module):
    """
    A PyTorch module for reconstructing images from latent representations.

    Attributes:
        autoencoder: The autoencoder model used for decoding.
        scale_factor: Scaling factor applied to the input before decoding.
    """

    def __init__(self, autoencoder: torch.nn.Module, scale_factor: float = 1.0):
        super().__init__()
        self.autoencoder = autoencoder
        self.scale_factor = scale_factor

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode the input latent representation to an image.

        Args:
            z (torch.Tensor): The input latent representation.

        Returns:
            torch.Tensor: The reconstructed image.
        """
        recon_pt_nda = self.autoencoder.decode_stage_2_outputs(z / self.scale_factor)
        return recon_pt_nda


def get_pred_path(sample: dict, output_dir: Path) -> Path:
    img_path = Path(sample["image"].meta["filename_or_obj"][0])
    ses_path = img_path.parent
    sub_path = ses_path.parent

    return output_dir / sub_path.name / ses_path.name / img_path.name
