# MAISI (3D Model - Single Modality)

## Workflow

0. Set up environment
1. Prepare data and configs
2. Test autoencoder and create embeddings
3. Train unconditional diffusion model
4. Train ControlNet for conditional generation
5. Test ControlNet
---
## 0. Set Up Environment

### 0.1 Python Virtual Environment

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 0.2 Wandb

Create a wandb account, get an API key from https://wandb.ai/authorize and add it to your environment variables (if you don't want to add it every time you start a new terminal, add it to your `.bashrc` or `.zshrc` file):

```bash
export WANDB_API_KEY=<your_api_key>
```

## 1. Prepare Data and Configs

### 1.1 Dataset Format and Configs

Dataset should have the following structure:

```
project         <--- data_base_dir         
└── subject
    └── session
```

Session directories should contain image files, brain mask files and region-of-interest mask files (tumor mask). Subject directories should contain time interval files (`intervals-days.txt`) and dose files.

To set up the config files, run the following command (also see example usage in the module source code):

```bash
python -m data.configure_paths \
    --data_base_dir <data_base_dir> \
    --output_dir <output_dir> \
    --img_filename <img_filename> \
    --brain_mask_filename <brain_mask_filename> \
    --roi_mask_filename <roi_mask_filename> \
    --dose_filename <dose_filename>
```

Where `data_base_dir` is the path to the dataset (as shown above in the dataset structure), `output_dir` is the path to the output directory (for training and inference runs), `img_filename` is the name of the image file, `brain_mask_filename` is the name of the brain mask file, `roi_mask_filename` is the name of the region-of-interest (tumor mask) file, and `dose_filename` is the name of the dose file.

> [!WARNING]  
> Training runs can consume a lot of disk space, make sure the output directory has enough space to store multiple model checkpoints.

### 1.2 Create Datalists and Configure Image Dimensions/Stats

```bash
python -m data.create_datalist --mode unconditional --output_filename datalist_diff_model.json

python -m data.create_datalist --mode conditional --output_filename datalist_controlnet.json

python -m data.configure_dims_and_stats
```

---

## 2. Test Autoencoder and Create Embeddings

To test the autoencoder on a few samples, run:

```bash
python -m data.create_embeddings --num_samples 2 --with_recon
```
and inspect the printed `.png` files for reconstructions.

To create all the latent embeddings that the diffusion model and ControlNet will be trained on, run:

```bash
python -m data.create_embeddings --run_name <run_name>
```

---

## 3. Diffusion Model Training

```bash
python -m train.diff_model_train --run_name <run_name>
```

Model outputs and checkpoints will be saved to the run directory (in the project's `output_dir`).

---

## 4. ControlNet Training

Make sure `trained_diff_model_path` in the environment config file points to the trained diffusion model checkpoint.

```bash
python -m train.controlnet_train --mode <mode> --run_name <run_name>
```

Where `<mode>` is either `concat` or `embed`. Model outputs and checkpoints will be saved to the run directory (in the project's `output_dir`).

---

## 5. Test ControlNet

Make sure `trained_diff_model_path` and `trained_controlnet_path` in the environment config file point to the trained diffusion model and ControlNet checkpoints, respectively.

```bash
python -m infer.controlnet_infer --mode <mode> --run_name <run_name>
```

Where `<mode>` is either `concat` or `embed`. Metrics and output plots will be saved to the run directory (in the project's `output_dir`).