from __future__ import annotations
from monai.data.dataloader import DataLoader

import argparse
from argparse import Namespace
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from monai.inferers import SlidingWindowInferer
from monai.transforms import ResizeWithPadOrCrop
from monai.utils import set_determinism

from utils.diff_model_setting import load_configs, setup_logging
from data.dataloaders import get_controlnet_dataloaders
from eval.controlnet_eval import evaluate_predictions, save_metrics
from models.autoencoder import load_autoencoder
from models.diff_model import load_diff_model
from models.controlnet import load_controlnet
from plot.plot import plot_predictions
from utils.utils import (
    ReconModel,
    add_timestamp,
    define_instance,
    dynamic_infer,
    save_image,
    save_config,
    run_dist,
    get_pred_path,
)


@torch.inference_mode()
def controlnet_infer(
    sample: dict,
    controlnet: torch.nn.Module,
    unet: torch.nn.Module,
    recon_model: torch.nn.Module,
    noise_scheduler: torch.nn.Module,
    device: torch.device,
    args: Namespace,
    logger,
) -> np.ndarray:
    """
    Generate a single synthetic image using a latent diffusion model with controlnet.

    Args:
        sample: The sample dict from the dataloader.
        controlnet: The controlnet model.
        unet: The diffusion U-Net model.
        recon_model: The reconstruction model.
        noise_scheduler: The noise scheduler for the diffusion process.
        device: The device to run the computation on.
        args: Configuration arguments.
        logger: Logger instance.

    Returns:
        Generated synthetic image as numpy array.
    """
    dose = sample["dose"].to(device)                        # [1, C, H, W, D] - Dose maps
    baseline_emb = sample["baseline_emb"].to(device)        # [1, C, H, W, D] - Baseline embeddings
    baseline = sample["baseline"].to(device)                # [1, C, H, W, D] - Raw baseline images
    fu_time = sample["fu_time"].to(device).unsqueeze(-1)    # [1, 1] - Follow-up time

    logger.info(f"Baseline: {baseline.meta['filename_or_obj'][0]}")
    logger.info(f"Dose: {dose.meta['filename_or_obj'][0]}")
    
    # Choose baseline input based on mode
    # - concat: use raw baseline (same shape as dose)
    # - embed: use baseline embedding (different shape, added in latent space)
    baseline_input = baseline if args.mode == "concat" else baseline_emb

    # Generate random noise with same shape as latent
    noise = torch.randn_like(baseline_emb)
    logger.info(f"noise: {noise.device}, {noise.dtype}, {noise.shape}, {type(noise)}")

    # Set up noise scheduler timesteps
    noise_scheduler.set_timesteps(
        num_inference_steps=args.controlnet_infer["num_inference_steps"],
        input_img_size_numel=torch.prod(torch.tensor(noise.shape[2:])),
    )
    all_timesteps = noise_scheduler.timesteps
    all_next_timesteps = torch.cat((all_timesteps[1:], torch.tensor([0], dtype=all_timesteps.dtype)))

    img = noise
    start_time = time.time()

    with torch.amp.autocast("cuda", enabled=True):
        for t, next_t in zip(all_timesteps, all_next_timesteps):
            controlnet_inputs = {
                "x": img,
                "timesteps": torch.Tensor((t,)).to(device),
                "dose": dose,
                "baseline": baseline_input,
                "fu_times": fu_time,
            }
            down_block_res_samples, mid_block_res_sample = controlnet(**controlnet_inputs)

            unet_inputs = {
                "x": img,
                "timesteps": torch.Tensor((t,)).to(device),
                "down_block_additional_residuals": down_block_res_samples,
                "mid_block_additional_residual": mid_block_res_sample,
            }
            model_output = unet(**unet_inputs)

            img, _ = noise_scheduler.step(model_output, t, img, next_t)

        # Clean up intermediate variables
        del (
            unet_inputs,
            controlnet_inputs,
            model_output,
            dose,
            baseline,
            down_block_res_samples,
            mid_block_res_sample,
        )
        gc.collect()
        torch.cuda.empty_cache()

        # Reconstruct from latent
        inferer = SlidingWindowInferer(
            roi_size=args.controlnet_infer["autoencoder_sliding_window_infer_size"],
            sw_batch_size=1,
            progress=True,
            mode="gaussian",
            overlap=args.controlnet_infer["autoencoder_sliding_window_infer_overlap"],
            sw_device=device,
            device=torch.device("cpu"),
        )

        output = dynamic_infer(inferer, recon_model, img)
        output = ResizeWithPadOrCrop(spatial_size=args.raw_img_dim)(output.squeeze(0))
        output = output.squeeze().cpu().detach().numpy()
        output = np.clip(output, 0, 1)

        end_time = time.time()
        logger.info(f"Completed denoising + decoding in {end_time - start_time:.2f} seconds")

        torch.cuda.empty_cache()

    return output


def controlnet_infer_dataset(
    controlnet: torch.nn.Module,
    unet: torch.nn.Module,
    recon_model: torch.nn.Module,
    dataloader: DataLoader,
    noise_scheduler: torch.nn.Module,
    output_dir: Path,
    device: torch.device,
    args: Namespace,
) -> None:
    """
    Run inference for all samples in a dataloader using ControlNet.

    Args:
        controlnet: ControlNet model.
        unet: UNet model (frozen diffusion model).
        recon_model: Recon model.
        dataloader: DataLoader for the dataset.
        noise_scheduler: Noise scheduler for the diffusion process.
        output_dir: Output directory for saving the results.
        device: Device to run inference on.
        args: Configuration arguments.
    """
    controlnet.eval()
    unet.eval()
    recon_model.eval()

    logger = setup_logging("controlnet_infer")

    for idx, sample in enumerate(dataloader):
        logger.info(f"Processing sample {idx + 1}/{len(dataloader)}")

        output = controlnet_infer(
            sample=sample,
            controlnet=controlnet,
            unet=unet,
            recon_model=recon_model,
            noise_scheduler=noise_scheduler,
            device=device,
            args=args,
            logger=logger,
        )

        output_path = get_pred_path(sample, output_dir)
        save_image(output, str(output_path))
        logger.info(f"Saved output to {output_path}") 


def main(args: Namespace, rank: int, device: torch.device) -> None:
    """
    Main function to run ControlNet inference.

    Args:
        args: Configuration arguments.
        rank: Process rank.
        device: Device to run inference on.
    """
    logger = setup_logging("controlnet_infer")
    random_seed = args.controlnet_infer["random_seed"]
    set_determinism(random_seed)

    # If prev_run_dir given, use it directly (just recompute metrics)
    # Otherwise create new run dir
    if args.prev_run_dir:
        run_dir = Path(args.prev_run_dir)
        logger.info(f"Using existing run directory: {run_dir}")
    else:
        run_dir = Path(args.output_dir) / args.run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            save_config(args, run_dir)
    
    pred_dir = run_dir / "predictions"
    
    # Load datalist for evaluation
    with open(args.json_datalist_path, "r") as f:
        datalist = json.load(f)
    test_datalist = datalist["test"][:args.num_samples] if args.num_samples else datalist["test"]
    
    # Run inference only if no prev_run_dir
    if not args.prev_run_dir:
        # Get dataloader for inference
        _, _, test_dataloader = get_controlnet_dataloaders(
            json_datalist_path=args.json_datalist_path,
            args=args,
            rank=rank,
            logger=logger,
        )
        
        # Override conditioning_embedding_in_channels based on mode
        args.controlnet_def["conditioning_embedding_in_channels"] = 1 if args.mode == "embed" else 2
        
        unet = load_diff_model(
            trained_diff_model_path=args.trained_diff_model_path,
            model_def_args=args,
            device=device,
        )
        
        controlnet = load_controlnet(
            trained_controlnet_path=args.trained_controlnet_path,
            unet=unet,
            model_def_args=args,
            device=device,
        )
        
        autoencoder = load_autoencoder(
            trained_autoencoder_path=args.trained_autoencoder_path,
            model_def_args=args,
            device=device,
        )

        recon_model = ReconModel(autoencoder).to(device)
        noise_scheduler = define_instance(args, "noise_scheduler")

        controlnet_infer_dataset(
            controlnet=controlnet,
            unet=unet,
            recon_model=recon_model,
            dataloader=test_dataloader,
            noise_scheduler=noise_scheduler,
            output_dir=pred_dir,
            device=device,
            args=args,
        )
    
    results_df = evaluate_predictions(
        datalist=test_datalist,
        data_base_dir=args.data_base_dir,
        run_dir=str(run_dir),
        metrics=args.controlnet_infer["test_metrics"],
        prev_run_dir=args.prev_run_dir,
        rank=rank,
        logger=logger,
    )

    if rank == 0:
        save_metrics(results_df, run_dir / "metrics.csv")
        logger.info(f"Metrics saved to {run_dir / 'metrics.csv'}")
        plot_predictions(
            run_dir=str(run_dir),
            args=args,
            rank=rank,
            num_samples=1,
            logger=logger,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ControlNet Inference")
    parser.add_argument("--env_config", type=str, default="./configs/env_config_controlnet_infer.json")
    parser.add_argument("--model_config", type=str, default="./configs/model_config_controlnet_train.json")
    parser.add_argument("--model_def", type=str, default="./configs/config_maisi3d-rflow.json")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--prev_run_dir", type=str, default=None)
    parser.add_argument("--mode", type=str, required=True, choices=["embed", "concat"])
    parser.add_argument("--run_name", type=str, required=True)
    args = parser.parse_args()
    
    load_configs(args, [args.env_config, args.model_config, args.model_def])
    args.run_name = add_timestamp(args.run_name)
    
    run_dist(main, args)