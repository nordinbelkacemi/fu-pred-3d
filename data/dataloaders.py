"""Dataloader creation functions for diffusion model and ControlNet training/inference.

This module provides centralized dataloader creation with consistent transforms
and normalization across training, validation, and inference.
"""

import json
import logging
from argparse import Namespace
from pathlib import Path

import torch
import torch.distributed as dist
from monai.data import CacheDataset, DataLoader, partition_dataset
from monai.transforms import Compose, Lambdad, LoadImaged, ResizeWithPadOrCropd


def load_datalist(json_datalist_path: Path) -> dict:
    """Load datalist from JSON file.
    
    Args:
        json_datalist_path: Path to the datalist JSON file.
        
    Returns:
        Dict with keys 'train', 'val', 'test' containing sample lists.
    """
    with open(json_datalist_path, "r") as f:
        return json.load(f)


def get_diff_model_dataloader(
    json_datalist_path: Path,
    args: Namespace,
    rank: int,
    logger: logging.Logger,
) -> DataLoader:
    """
    Get dataloader for diffusion model training.
    
    Args:
        json_datalist_path: Path to the datalist JSON file.
        args: Configuration arguments.
        rank: Process rank for distributed training.
        logger: Logger instance.
        
    Returns:
        Training dataloader.
    """
    with open(json_datalist_path, "r") as f:
        datalist = json.load(f)

    train_files = datalist["train"][:args.num_samples] if args.num_samples else datalist["train"]

    if rank == 0:
        logger.info(f"train: {len(train_files)} file(s)")

    if dist.is_initialized():
        train_files = partition_dataset(
            data=train_files,
            num_partitions=dist.get_world_size(),
            even_divisible=True,
        )[rank]

    train_transforms = Compose([
        LoadImaged(keys=["image_emb"], ensure_channel_first=True),
    ])

    batch_size = args.diffusion_unet_train["batch_size"]
    cache_rate = args.diffusion_unet_train["cache_rate"]

    dataset = CacheDataset(train_files, train_transforms, cache_rate=cache_rate, num_workers=4)
    dataloader = DataLoader(dataset, num_workers=4, batch_size=batch_size, shuffle=True)

    return dataloader


def get_controlnet_dataloaders(
    json_datalist_path: Path,
    args: Namespace,
    rank: int,
    logger: logging.Logger,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Get dataloaders for ControlNet training/inference.
    
    Includes normalization transforms for dose and baseline using pre-computed stats.
    
    Args:
        json_datalist_path: Path to the datalist JSON file.
        args: Configuration arguments.
        rank: Process rank for distributed training.
        logger: Logger instance.
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    with open(json_datalist_path, "r") as f:
        datalist = json.load(f)

    train_files = datalist["train"][:args.num_samples] if args.num_samples else datalist["train"]
    val_files = datalist["train"][:args.num_samples] if args.num_samples else datalist["val"]
    test_files = datalist["test"][:args.num_samples] if args.num_samples else datalist["test"]
    
    if rank == 0:
        logger.info(f"train: {len(train_files)} file(s)")
        logger.info(f"val: {len(val_files)} file(s)")
        logger.info(f"test: {len(test_files)} file(s)")
    
    if dist.is_initialized():
        train_files = partition_dataset(
            data=train_files,
            num_partitions=dist.get_world_size(),
            even_divisible=True,
        )[rank]
        val_files = partition_dataset(
            data=val_files,
            num_partitions=dist.get_world_size(),
            even_divisible=False,
        )[rank]
        test_files = partition_dataset(
            data=test_files,
            num_partitions=dist.get_world_size(),
            even_divisible=True,
        )[rank]
    
    # Load normalization stats (must exist)
    stats_path = Path(str(json_datalist_path).replace(".json", "_normalization_stats.json"))
    if not stats_path.exists():
        raise FileNotFoundError(
            f"Normalization stats file not found: {stats_path}\n"
            "Run 'python -m data.configure_dims_and_stats' first."
        )
    
    logger.info(f"Loading normalization stats from {stats_path}")
    with open(stats_path, "r") as f:
        stats = json.load(f)
    
    for key in ["dose", "baseline"]:
        logger.info(f"{key} stats: mean={stats[key]['mean']:.4f}, std={stats[key]['std']:.4f}")
    
    dose_mean, dose_std = stats["dose"]["mean"], stats["dose"]["std"]
    baseline_mean, baseline_std = stats["baseline"]["mean"], stats["baseline"]["std"]
    
    # Train transforms (no raw image needed)
    train_transforms = Compose([
        LoadImaged(keys=["image_emb", "baseline_emb", "baseline", "dose", "roi_mask"], ensure_channel_first=True),
        ResizeWithPadOrCropd(keys=["dose", "baseline"], spatial_size=args.training_img_dim),
        Lambdad(keys=["fu_time"], func=lambda x: torch.tensor(x, dtype=torch.float32)),
        Lambdad(keys=["dose"], func=lambda x: (x - dose_mean) / dose_std),
        Lambdad(keys=["baseline"], func=lambda x: (x - baseline_mean) / baseline_std),
    ])
    
    # Val/Test transforms (include raw image for metrics)
    val_test_transforms = Compose([
        LoadImaged(keys=["image", "image_emb", "baseline_emb", "baseline", "dose", "roi_mask"], ensure_channel_first=True),
        ResizeWithPadOrCropd(keys=["dose", "baseline"], spatial_size=args.training_img_dim),
        Lambdad(keys=["fu_time"], func=lambda x: torch.tensor(x, dtype=torch.float32)),
        Lambdad(keys=["dose"], func=lambda x: (x - dose_mean) / dose_std),
        Lambdad(keys=["baseline"], func=lambda x: (x - baseline_mean) / baseline_std),
    ])
    
    batch_size = args.controlnet_train["batch_size"]
    cache_rate = args.controlnet_train["cache_rate"]
    num_workers = args.controlnet_train["num_workers"]
    train_shuffle = False if args.num_samples else True
    
    train_dataset = CacheDataset(train_files, train_transforms, cache_rate=cache_rate, num_workers=num_workers)
    train_loader = DataLoader(train_dataset, num_workers=num_workers, batch_size=batch_size, shuffle=train_shuffle)
    
    val_dataset = CacheDataset(val_files, val_test_transforms, cache_rate=cache_rate, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, num_workers=num_workers, batch_size=1, shuffle=False)
    
    test_dataset = CacheDataset(test_files, val_test_transforms, cache_rate=0, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, num_workers=num_workers, batch_size=1, shuffle=False)
    
    return train_loader, val_loader, test_loader
