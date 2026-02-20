"""Finetuning script for RAR on custom image datasets.

Based on the original RAR training script.
Adapted for finetuning on local image folders with labels.
"""
import math
import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import argparse

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from accelerate.utils import set_seed
from accelerate import Accelerator
from omegaconf import OmegaConf
from huggingface_hub import hf_hub_download

from utils.logger import setup_logger
from utils.train_utils import (
    create_model_and_loss_module, create_pretrained_tokenizer,
    create_optimizer, create_lr_scheduler, save_checkpoint, 
    train_one_epoch_generator
)


class CustomImageDataset(Dataset):
    """Custom dataset for loading images with labels from a folder."""
    
    def __init__(self, 
                 image_dir: str, 
                 label_file: Optional[str] = None,
                 transform=None):
        """
        Args:
            image_dir: Directory with all the images
            label_file: JSON file containing image filename to label mappings
            transform: Optional transform to be applied on images
        """
        self.image_dir = image_dir
        self.transform = transform
        
        # Get all image files
        self.image_files = [f for f in os.listdir(image_dir) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # Load labels if available
        self.labels = {}
        if label_file and os.path.exists(label_file):
            with open(label_file, 'r') as f:
                self.labels = json.load(f)
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        
        # Get label if available, otherwise use filename as label
        label = self.labels.get(img_name, img_name)
        
        return {"image": image, "class_id": label, "file_name": img_name}


def create_custom_dataloader(config, logger, accelerator):
    """Create dataloader for custom image dataset."""
    # Define image transformations
    transform = transforms.Compose([
        transforms.Resize((config.dataset.image_size, config.dataset.image_size)),
        transforms.ToTensor(),
    ])
    
    # Create dataset
    dataset = CustomImageDataset(
        image_dir=config.dataset.image_dir,
        label_file=config.dataset.label_file,
        transform=transform
    )
    
    logger.info(f"Created dataset with {len(dataset)} images from {config.dataset.image_dir}")
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=config.training.per_gpu_batch_size,
        shuffle=True,
        num_workers=config.dataset.num_workers,
        pin_memory=True,
    )
    
    assert dataloader, "data loader is nothing after creation"
    
    return dataloader  # Return None for validation dataloader

def get_config():
    """Parse command-line arguments and load the configuration."""
    parser = argparse.ArgumentParser(description="RAR Finetuning Script")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    args = parser.parse_args()
    
    # Load config from YAML file
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Config file not found: {args.config}")
    
    config = OmegaConf.load(args.config)
    return config


def main():
    workspace = os.environ.get('WORKSPACE', '')
    torch.hub.set_dir(workspace + "/models/hub")

    config = get_config()
    # Enable TF32 on Ampere GPUs.
    if config.training.enable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    output_dir = config.experiment.output_dir
    os.makedirs(output_dir, exist_ok=True)
    config.experiment.logging_dir = os.path.join(output_dir, "logs")

    # Whether logging to Wandb or Tensorboard.
    tracker = "tensorboard"
    if config.training.enable_wandb:
        tracker = "wandb"

    accelerator = Accelerator(
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        mixed_precision=config.training.mixed_precision,
        log_with=tracker,
        project_dir=config.experiment.logging_dir,
        split_batches=False,
    )

    logger = setup_logger(name="RAR-Finetune", log_level="INFO",
     output_file=f"{output_dir}/log{accelerator.process_index}.txt")

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.

    # If passed along, set the training seed now.
    if config.training.seed is not None:
        set_seed(config.training.seed, device_specific=True)

    # Get maskgit-vq tokenizer
    tokenizer = create_pretrained_tokenizer(config)
    tokenizer = tokenizer.to(accelerator.device)

    # Create model - we'll load from pretrained weights
    model, ema_model, loss_module = create_model_and_loss_module(
        config, logger, accelerator, model_type="rar")
    
    model = model.to(accelerator.device)
    
    # Load pretrained weights if specified
    if config.model.pretrained_model_path:
        logger.info(f"Loading pretrained model from {config.model.pretrained_model_path}")
        if os.path.exists(config.model.pretrained_model_path):
            model.load_pretrained_weight(config.model.pretrained_model_path)
        else:
            logger.warning(f"Pretrained model path {config.model.pretrained_model_path} does not exist!")

    optimizer, _ = create_optimizer(config, logger, model, loss_module,
                                    need_discrminator=False)

    lr_scheduler, _ = create_lr_scheduler(
        config, logger, accelerator, optimizer, discriminator_optimizer=None)

    # Create custom dataloader for our images
    train_dataloader = create_custom_dataloader(config, logger, accelerator)
    
    print(train_dataloader)
    
    assert train_dataloader, "Data loader is None"

    # Prepare everything with accelerator
    logger.info("Preparing model, optimizer and dataloaders")
    
    if config.training.use_ema:
        ema_model.to(accelerator.device)

    num_examples = len(train_dataloader.dataset)
    num_batches = len(train_dataloader)
    
    # Recalculate training steps
    num_update_steps_per_epoch = math.ceil(num_batches / config.training.gradient_accumulation_steps)
    
    if num_update_steps_per_epoch == 0:
        num_update_steps_per_epoch = 1
    
    num_train_epochs = math.ceil(config.training.max_train_steps / num_update_steps_per_epoch)

    # Start training
    logger.info("***** Running finetuning *****")
    logger.info(f"  Num examples = {num_examples}")
    logger.info(f"  Num batches per epoch = {num_batches}")
    logger.info(f"  Num Epochs = {num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {config.training.per_gpu_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {config.training.gradient_accumulation_steps}")
    
    global_step = 0
    first_epoch = 0

    for current_epoch in range(first_epoch, num_train_epochs):
        accelerator.print(f"Epoch {current_epoch}/{num_train_epochs-1} started.")
        global_step = train_one_epoch_generator(config, logger, accelerator,
                            model, ema_model, loss_module,
                            optimizer,
                            lr_scheduler,
                            train_dataloader,
                            tokenizer,
                            global_step,
                            model_type="rar")
        
        # Save checkpoint after each epoch
        if current_epoch % config.experiment.checkpoint_every == 0:
            save_checkpoint(model, output_dir, accelerator, global_step, logger=logger)
        
        # Stop training if max steps is reached
        if global_step >= config.training.max_train_steps:
            accelerator.print(
                f"Finishing training: current_epoch is >= Max train steps: {global_step} >= {config.training.max_train_steps}"
            )
            break

    accelerator.wait_for_everyone()
    
    # Save the final trained checkpoint
    if accelerator.is_main_process:
        model = accelerator.unwrap_model(model)
        if config.training.use_ema:
            ema_model.copy_to(model.parameters())
        model.save_pretrained_weight(os.path.join(output_dir, "final_model"))
        
        logger.info(f"Finetuning completed! Final model saved to {os.path.join(output_dir, 'final_model')}")
    
    accelerator.end_training()


if __name__ == "__main__":
    main()