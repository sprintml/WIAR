import os
import sys
import argparse
import json
import numpy as np
import torch
import torchvision
from sklearn import metrics
import PIL.Image as PImage

sys.path.append("./VAR")
sys.path.append("../rar")

from omegaconf import open_dict
from hydra import initialize, compose
from src.models import GeneralVARWrapper
from extended_watermark_processor import WatermarkDetector
from src import gen_models


def normalize_01_into_pm1(x):
    """Normalize x from [0, 1] to [-1, 1] by (x*2) - 1"""
    return x.add(x).add(-1)


def pil_loader(path):
    with open(path, 'rb') as f:
        img: PImage.Image = PImage.open(f).convert('RGB')
    return img


def get_model(model: str, split: str) -> GeneralVARWrapper:
    with initialize(config_path="var_conf", version_base=None):
        config = compose("config").cfg
        dataset_cfg = compose("dataset/imagenet").dataset
        model_cfg = compose(f"model/{model}").model
    with open_dict(dataset_cfg):
        dataset_cfg.split = split
    with open_dict(model_cfg):
        model_cfg.device = "cuda"
        model_cfg.seed = config.seed
    return gen_models[model_cfg.name](config, model_cfg, dataset_cfg)


def main(args):
    device = "cuda"
    
    # Load VAR model for tokenization
    model = get_model(args.model_architecture, "val")
    vocab_size = model.tokenizer.vocab_size
    model.generator.eval()
    model.tokenizer.eval()
    
    # Initialize watermark detector (matching var_run_watermarked_sample.py settings)
    watermark_detector = WatermarkDetector(
        vocab=list(range(vocab_size)),
        gamma=0.25,  # should match original setting
        seeding_scheme="selfhash",  # should match original setting
        device=device,
        tokenizer=None,
        z_threshold=4.0,
        normalizers=[],
        ignore_repeated_ngrams=True
    )
    
    z_score = []
    true_label = []
    
    watermarked_images_path = args.watermarked_dir
    clean_images_path = args.clean_dir
    
    # Process watermarked images
    print(f"Processing watermarked images from {watermarked_images_path}...")
    for i, filename in enumerate(os.listdir(watermarked_images_path)):
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        image_path = os.path.join(watermarked_images_path, filename)
        
        # Load and preprocess image (same as var_run_watermarked_sample.py)
        input_img = normalize_01_into_pm1(
            torchvision.transforms.ToTensor()(pil_loader(image_path))
        ).unsqueeze(0).to(device=device)
        
        # Tokenize image
        new_tokens = model.tokenizer.img_to_idxBl(input_img, model.generator.patch_nums)
        new_tokens = torch.cat([tok.squeeze(0) for tok in new_tokens], dim=0)
        
        # Detect watermark
        score_dict = watermark_detector.detect(tokenized_text=new_tokens)
        z_score.append(score_dict["z_score"])
        true_label.append(1)
        print(f"[watermarked] {filename}: z-score = {score_dict['z_score']:.4f}")
    
    # Process clean images
    print(f"Processing clean images from {clean_images_path}...")
    for i, filename in enumerate(os.listdir(clean_images_path)):
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        image_path = os.path.join(clean_images_path, filename)
        
        # Load and preprocess image (same as var_run_watermarked_sample.py)
        input_img = normalize_01_into_pm1(
            torchvision.transforms.ToTensor()(pil_loader(image_path))
        ).unsqueeze(0).to(device=device)
        
        # Tokenize image
        new_tokens = model.tokenizer.img_to_idxBl(input_img, model.generator.patch_nums)
        new_tokens = torch.cat([tok.squeeze(0) for tok in new_tokens], dim=0)
        
        # Detect watermark
        score_dict = watermark_detector.detect(tokenized_text=new_tokens)
        z_score.append(score_dict["z_score"])
        true_label.append(0)
        print(f"[clean] {filename}: z-score = {score_dict['z_score']:.4f}")
    
    # Compute metrics (same as RAR detect_watermark.py)
    fpr, tpr, threshold = metrics.roc_curve(true_label, z_score)
    auc = metrics.auc(fpr, tpr)
    acc = np.max(1 - (fpr + (1 - tpr)) / 2)
    print(f"Threshold: {threshold[np.where(fpr < .01)[0][-1]]}")
    low = tpr[np.where(fpr < .01)[0][-1]]
    
    print(f'auc: {auc}, acc: {acc}, TPR@1%FPR: {low}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser("VAR Watermark Detection")
    parser.add_argument("--watermarked_dir", type=str, required=True,
                        help="Directory containing watermarked images")
    parser.add_argument("--clean_dir", type=str, required=True,
                        help="Directory containing clean images")
    parser.add_argument("--model_architecture", type=str, default="var_16",
                        choices=["var_16", "var_20", "var_24", "var_30"],
                        help="VAR model architecture to use for tokenization")
    
    args = parser.parse_args()
    main(args)
