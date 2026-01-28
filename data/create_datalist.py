"""Create datalist JSON files for training.

This script creates datalist JSON files for:
- Unconditional diffusion model training (all sessions in train split)
- Conditional ControlNet training (baseline -> follow-up pairs with train/val/test splits)

Usage:
    python -m data.create_datalist --mode unconditional --output_filename datalist_diff_model.json
    python -m data.create_datalist --mode conditional --output_filename datalist_controlnet.json
"""

import argparse
import json
import numpy as np
from pathlib import Path

from utils.diff_model_setting import load_configs


N = 27
splits = {
    "val": [10, 18],
    "test": [1, 13],
}
splits["train"] = sorted(list(set(range(1, N + 1)) - set(splits["val"]) - set(splits["test"])))

exclude_sessions = {
    # key: patient_id, value: sessions to exclude
    19: range(1, 4),
    26: range(1, 15),
    13: range(11, 17),
}

ENV_CONFIG_PATHS = {
    "conditional": [
        "./configs/env_config_controlnet_train.json",
        "./configs/env_config_controlnet_infer.json",
    ],
    "unconditional": [
        "./configs/env_config_diff_model_train.json",
        "./configs/env_config_diff_model_infer.json",
        "./configs/env_config_create_emb.json",
    ],
}


def require_exists(paths):
    if not isinstance(paths, list):
        paths = [paths]
    for path in paths:
        if not path.exists():
            raise ValueError(f"File not found: {path}")


def update_config(config_path: str, json_datalist_path: str) -> None:
    with open(config_path, "r") as f:
        config = json.load(f)

    config["json_datalist_path"] = json_datalist_path

    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)
        
    print(f"Updated json_datalist_path in config file: {config_path}")


def get_patient_data_by_split(data_base_dir, exclude_sessions):
    """Get patient data organized by split.
    
    Returns:
        dict: data[split][patient_id] = {
            "session_dirs": list of Path objects for session directories,
            "fu_times": list of int, cumulative follow-up times in days,
            "exclude": list of bool, whether each session should be excluded,
            "patient_dir": Path object for the patient directory,
        }
        
    Note: If the baseline (ses-01) is excluded, all sessions for that patient should be excluded.
    """
    train_split = []
    for i in splits["train"]:
        if (Path(data_base_dir) / f"sub-{i:02d}").exists():
            train_split.append(i)
    splits["train"] = train_split
    
    data = {split: {} for split in splits}
    
    for split, patient_ids in splits.items():
        for patient_id in patient_ids:
            patient_dir = Path(data_base_dir) / f"sub-{patient_id:02d}"
            session_dirs = sorted(patient_dir.glob("ses-*"))

            first_session_num = int(session_dirs[0].name.split("-")[1])
            if first_session_num != 1:
                raise ValueError(f"First session must be ses-01, but found {session_dirs[0].name}")
            
            intervals_file = patient_dir / "intervals-days.txt"
            if intervals_file.exists():
                with open(intervals_file, "r") as f:
                    intervals = [int(line.strip()) for line in f.readlines() if line.strip()]
                    if len(intervals) != len(session_dirs) - 1:
                        raise ValueError(
                            f"{len(intervals)} time intervals in sub-{patient_id}, "
                            f"but have {len(session_dirs)} sessions (expected {len(session_dirs) - 1} intervals). "
                            f"Patient dir: {patient_dir}"
                        )
            else:
                raise ValueError(f"Intervals file not found at {intervals_file}")
            
            fu_times = np.concatenate([[0], np.cumsum(intervals)]).tolist()
            
            exclude = []
            for session_dir in session_dirs:
                session_num = int(session_dir.name.split("-")[1])
                should_exclude = patient_id in exclude_sessions and session_num in exclude_sessions[patient_id]
                exclude.append(should_exclude)
            
            if exclude[0] and not all(exclude):
                raise ValueError(f"If baseline is excluded, all sessions must be excluded for patient {patient_id}")
            
            data[split][patient_id] = {
                "session_dirs": session_dirs,
                "fu_times": fu_times,
                "exclude": exclude,
                "patient_dir": patient_dir,
            }
    
    return data


def create_unconditional_datalist(patient_data, args):
    """Create unconditional datalist (diff_model datalist): all sessions merged into train split.
    
    For unconditional generation, we don't need val/test splits - all sessions are used for training.
    
    Returns:
        tuple: (datalist, breakdown) where breakdown maps split -> patient_id -> list of session names
    """
    datalist = {"train": []}
    breakdown = {"train": {}}
    
    for split, patients in patient_data.items():
        for patient_id, patient_info in patients.items():
            session_dirs = patient_info["session_dirs"]
            exclude = patient_info["exclude"]
            
            included_sessions = []
            for session_dir, should_exclude in zip(session_dirs, exclude):
                if should_exclude:
                    continue
                
                included_sessions.append(session_dir.name)
                    
                img_path = session_dir / args.img_filename
                roi_mask_path = session_dir / args.roi_mask_filename
                brain_mask_path = session_dir / args.brain_mask_filename
                require_exists([img_path, roi_mask_path, brain_mask_path])
                
                emb_path = Path(str(img_path).replace(args.data_base_dir, args.embedding_base_dir).replace(".nii.gz", "_emb.nii.gz"))
                
                datalist["train"].append({
                    "image": str(img_path),
                    "image_emb": str(emb_path),
                    "roi_mask": str(roi_mask_path),
                    "brain_mask": str(brain_mask_path),
                })
            
            if included_sessions:
                breakdown["train"][patient_id] = included_sessions
    
    return datalist, breakdown


def create_conditional_datalist(patient_data, args):
    """Create conditional datalist for controlnet training.
    
    Args:
        patient_data: dict from get_patient_data_by_split
        args: namespace with img_filename, data_base_dir, embedding_base_dir, 
              dose_filename, roi_mask_filename
    
    Returns:
        tuple: (datalist, breakdown) where:
            - datalist has keys "train", "val", "test", each containing sample dicts
            - breakdown maps split -> patient_id -> list of session names
    """
    datalist = {"train": [], "val": [], "test": []}
    breakdown = {"train": {}, "val": {}, "test": {}}
    
    for split, patients in patient_data.items():
        for patient_id, patient_info in patients.items():
            session_dirs = patient_info["session_dirs"]
            fu_times = patient_info["fu_times"]
            exclude = patient_info["exclude"]
            patient_dir = patient_info["patient_dir"]

            if exclude[0]:
                continue
            
            dose_path = patient_dir / args.dose_filename
            baseline_path = session_dirs[0] / args.img_filename
            require_exists([dose_path, baseline_path])
            
            baseline_emb_path = Path(str(baseline_path).replace(args.data_base_dir, args.embedding_base_dir).replace(".nii.gz", "_emb.nii.gz"))
            
            included_sessions = []
            for session_dir, fu_time, should_exclude in zip(session_dirs[1:], fu_times[1:], exclude[1:]):
                if should_exclude:
                    continue
                
                included_sessions.append(session_dir.name)
                    
                fu_path = session_dir / args.img_filename
                roi_mask_path = session_dir / args.roi_mask_filename
                brain_mask_path = session_dir / args.brain_mask_filename
                require_exists([fu_path, roi_mask_path, brain_mask_path])

                fu_emb_path = Path(str(fu_path).replace(args.data_base_dir, args.embedding_base_dir).replace(".nii.gz", "_emb.nii.gz"))

                datalist[split].append({
                    "image": str(fu_path),
                    "image_emb": str(fu_emb_path),
                    "baseline": str(baseline_path),
                    "baseline_emb": str(baseline_emb_path),
                    "dose": str(dose_path),
                    "fu_time": fu_time,
                    "roi_mask": str(roi_mask_path),
                    "brain_mask": str(brain_mask_path),
                })
            
            if included_sessions:
                breakdown[split][patient_id] = included_sessions
    
    return datalist, breakdown


def create_datalist_json(args):
    """
    Creates a datalist JSON for a dataset in the format described in the README.md file.
    """
    patient_data = get_patient_data_by_split(args.data_base_dir, exclude_sessions)
    
    if args.mode == "unconditional":
        datalist, breakdown = create_unconditional_datalist(patient_data, args)
    elif args.mode == "conditional":
        datalist, breakdown = create_conditional_datalist(patient_data, args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    datalist_file_path = Path(args.data_base_dir) / args.output_filename
    with open(datalist_file_path, "w") as f:
        json.dump(datalist, f, indent=4)
    
    print("\nBreakdown by patient:")
    for split, patients in breakdown.items():
        if not patients:
            continue
        print(f"  {split}:")
        for patient_id in sorted(patients.keys()):
            sessions = patients[patient_id]
            session_nums = [int(s.split("-")[1]) for s in sessions]
            print(f"    patient {patient_id}: {len(sessions)} sessions {session_nums}")

    print(f"Datalist JSON file saved at {datalist_file_path}")
    for split, samples in datalist.items():
        print(f"  {split}: {len(samples)} samples")
    
    for config_path in ENV_CONFIG_PATHS[args.mode]:
        update_config(config_path, str(datalist_file_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create datalist JSON for MAISI dataset")
    parser.add_argument("--env_config", type=str, default="./configs/env_config_datalist.json")
    parser.add_argument("--mode", type=str, required=True, choices=["unconditional", "conditional"])
    parser.add_argument("--output_filename", type=str, required=True)
    args = parser.parse_args()
    
    load_configs(args, args.env_config)
    
    create_datalist_json(args)
