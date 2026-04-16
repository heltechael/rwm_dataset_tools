# /data/rwm_dataset_tools/training/scripts/train_yolov11.py
import argparse
import yaml
import os
import sys
from pathlib import Path
from ultralytics import YOLO
from ultralytics.utils.loss import FocalLoss # Assuming this is the intended FocalLoss

# Add rwm_dataset_tools to Python path if running script directly from its location
# This helps in finding modules if the package isn't installed in editable mode everywhere.
# script_dir = Path(__file__).resolve().parent.parent.parent # rwm_dataset_tools root
# sys.path.append(str(script_dir))
# print(f"Adjusted sys.path: {sys.path}")


def load_config(config_path: str) -> dict:
    """Loads a YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    print(f"Loaded configuration from: {config_path}")
    return config

def main():
    parser = argparse.ArgumentParser(description='Train YOLOv11 model using a YAML configuration file.')
    parser.add_argument(
        '--config', 
        type=str, 
        required=True, 
        help='Path to the training YAML configuration file.'
    )
    parser.add_argument(
        '--model_weights', 
        type=str, 
        default=None, 
        help='(Optional) Override base model weights specified in the config file (path to .pt or YOLO version like "yolov11n.pt").'
    )
    parser.add_argument(
        '--device', 
        type=str, 
        default=None, 
        help='(Optional) Override device specified in the config (e.g., "0" or "0,1").'
    )
    cli_args = parser.parse_args()

    # Load main configuration from YAML
    config = load_config(cli_args.config)

    # --- 1. Model Loading ---
    model_cfg = config.get('model', {})
    # Override base_weights if provided via CLI
    base_weights = cli_args.model_weights if cli_args.model_weights is not None else model_cfg.get('base_weights', 'yolov11n.pt')
    print(f"Initializing model with base weights: {base_weights}")
    yolo_model = YOLO(base_weights)

    # --- 2. Loss Function Configuration ---
    loss_cfg = config.get('loss', {})
    if loss_cfg.get('type') == 'focal':
        print("Setting model.loss to FocalLoss instance.")
        yolo_model.loss = FocalLoss() 
    else:
        print("Using default Ultralytics loss function.")

    # --- 3. Training Arguments Preparation ---
    dataset_cfg = config.get('dataset', {})
    training_cfg = config.get('training', {})
    optimizer_cfg = config.get('optimizer', {})
    augmentation_cfg = config.get('augmentation', {})
    output_cfg = config.get('output', {})

    # Override device if provided via CLI
    effective_device = cli_args.device if cli_args.device is not None else training_cfg.get('device', '0')
    # Convert device string to list if multiple devices specified via config or CLI
    if isinstance(effective_device, str) and ',' in effective_device:
        effective_device = [int(x.strip()) for x in effective_device.split(',')]
    elif isinstance(effective_device, str): # Single device like "0" or "cpu"
        effective_device = effective_device 
    elif isinstance(effective_device, int): # Single int device
         effective_device = str(effective_device)


    train_args = {
        # Dataset
        "data": dataset_cfg.get('path'), # Path to dataset.yaml
        "imgsz": dataset_cfg.get('img_size', 1600),

        # Training loop
        "epochs": training_cfg.get('epochs', 100),
        "batch": training_cfg.get('batch_size', 3), # map batch_size to batch
        "workers": training_cfg.get('workers', 32),
        "device": effective_device,
        "patience": training_cfg.get('patience', 0), # 0 disables early stopping
        "save_period": training_cfg.get('save_period', 1),
        "cache": training_cfg.get('cache_images', True), # map cache_images to cache
        "rect": training_cfg.get('rect', False),
        "resume": training_cfg.get('resume', False),
        "close_mosaic": training_cfg.get('close_mosaic', 10), # epochs before end to disable mosaic
        
        # Optimizer
        "optimizer": optimizer_cfg.get('name', 'auto'),
        "lr0": optimizer_cfg.get('lr0', 0.01), # Ultralytics uses lr0
        "lrf": optimizer_cfg.get('lrf', 0.01), # Final OneCycleLR learning rate (lr0 * lrf)
        "momentum": optimizer_cfg.get('momentum', 0.937),
        "weight_decay": optimizer_cfg.get('weight_decay', 0.0005),
        "warmup_epochs": optimizer_cfg.get('warmup_epochs', 3.0),
        "warmup_momentum": optimizer_cfg.get('warmup_momentum', 0.8),
        "warmup_bias_lr": optimizer_cfg.get('warmup_bias_lr', 0.1),
        
        # Loss related gains / hyperparams
        "box": training_cfg.get('box_loss_gain', 7.5), # box loss gain
        "cls": training_cfg.get('cls_loss_gain', 2.5), # cls loss gain (scale with num classes)
        "dfl": training_cfg.get('dfl_loss_gain', 1.5), # dfl loss gain
        "label_smoothing": training_cfg.get('label_smoothing', 0.0),

        # Augmentations (all directly passed to train)
        "augment": augmentation_cfg.get('enable_augment', True), # master switch
        "hsv_h": augmentation_cfg.get('hsv_h', 0.015),
        "hsv_s": augmentation_cfg.get('hsv_s', 0.7),
        "hsv_v": augmentation_cfg.get('hsv_v', 0.4),
        "degrees": augmentation_cfg.get('degrees', 0.0),
        "translate": augmentation_cfg.get('translate', 0.1),
        "scale": augmentation_cfg.get('scale', 0.5),
        "shear": augmentation_cfg.get('shear', 0.0),
        "perspective": augmentation_cfg.get('perspective', 0.0),
        "flipud": augmentation_cfg.get('flipud', 0.0),
        "fliplr": augmentation_cfg.get('fliplr', 0.5),
        "mosaic": augmentation_cfg.get('mosaic', 1.0), # (0.0 to 1.0)
        "mixup": augmentation_cfg.get('mixup', 0.0),   # (0.0 to 1.0)
        "copy_paste": augmentation_cfg.get('copy_paste', 0.0), # (0.0 to 1.0)

        # Output / Logging
        "project": output_cfg.get('project', 'runs/detection'),
        "name": output_cfg.get('name', Path(cli_args.config).stem), # Use config filename as default run name
        "exist_ok": output_cfg.get('exist_ok', False),
        "verbose": output_cfg.get('verbose', True),
        "val": training_cfg.get('enable_validation', True), # map enable_validation to val

        # Other params from your original script
        "max_det": training_cfg.get('max_det', 10000),
        "agnostic_nms": training_cfg.get('agnostic_nms', True),
    }

    # Remove any None values if Ultralytics train doesn't handle them for certain keys
    # train_args = {k: v for k, v in train_args.items() if v is not None}
    # However, for many args, None can mean 'auto' or default. Be careful.
    # For example, device=None is fine. augment=None should not happen if default is True.

    print("\n--- Effective Training Arguments ---")
    # Print sorted by key for consistent output
    for key, value in sorted(train_args.items()):
        print(f"  {key}: {value}")
    print("----------------------------------\n")

    # --- 4. Start Training ---
    results = yolo_model.train(**train_args)
    
    print(f"Training completed. Results saved to project: {train_args['project']}, name: {train_args['name']}")
    print(f"Final results object: {results}")

if __name__ == "__main__":
    main()