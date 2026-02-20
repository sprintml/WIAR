import os
import argparse


import os.path as osp
import torch, torchvision
import numpy as np
import PIL.Image as PImage, PIL.ImageDraw as PImageDraw
from sklearn import metrics
import numpy as np
from torchvision import transforms
import glob

import torch.nn as nn
from torch import Tensor as T

import transformers
from extended_watermark_processor import WatermarkLogitsProcessor
from extended_watermark_processor import WatermarkDetector
from transformers import LogitsProcessor,LogitsProcessorList

import demo_util

from utils.train_utils import create_pretrained_tokenizer


def normalize_01_into_pm1(x):  # normalize x from [0, 1] to [-1, 1] by (x*2) - 1
    return x.add(x).add(-1)

def denormalize_pm1_into_01(x):
    return x.add(1).div(2)  # Normal version

def pil_loader(path):
    with open(path, 'rb') as f:
        img: PImage.Image = PImage.open(f).convert('RGB')
    return img


def main(args):

    config = demo_util.get_config("configs/training/generator/rar.yaml")

    device = "cuda"
    # maskgit-vq as tokenizer
    tokenizer = create_pretrained_tokenizer(config)

    tokenizer.to(device)

    tokenizer.eval()
    
    vocab_size = 1024

    watermark_detector = WatermarkDetector(vocab=list(range(vocab_size)),
                                    gamma=0.25, # should match original setting
                                    delta=2.0,
                                    seeding_scheme="selfhash", # should match original setting
                                    device=device, # must match the original rng device type
                                    tokenizer=tokenizer,
                                    z_threshold=4.0,
                                    normalizers=[],
                                    ignore_repeated_ngrams=True)

    z_score=[]
    true_label = []
    
    watermarked_images_path=args.watermarked_dir
    clean_images_path=args.clean_dir
    
    for i, filename in enumerate(os.listdir(watermarked_images_path)):
        if not (filename.endswith(".png") or filename.endswith(".jpg") or filename.endswith(".jpeg")):
            continue
        image_path = os.path.join(watermarked_images_path, filename) 
    
        input_img = torch.from_numpy(np.array(pil_loader(image_path)).astype(np.float32)).permute(2, 0, 1).unsqueeze(0) / 255.0
        preprocess = transforms.Compose([
            transforms.Resize(256)
        ])
        input_img = preprocess(input_img)
        input_img= input_img.to(device=device)
        new_tokens = tokenizer.encode(input_img)
        new_tokens =  torch.cat([t.squeeze(0) for t in new_tokens], dim=0)
        
        score_dict = watermark_detector.detect(tokenized_text = new_tokens)
        z_score.append(score_dict["z_score"])
        true_label.append(1)
        print(f"[watermarked] {filename}: z-score = {score_dict['z_score']:.4f}")
            
    for i, filename in enumerate(os.listdir(clean_images_path)):
        if not (filename.endswith(".png") or filename.endswith(".jpg") or filename.endswith(".jpeg")):
            continue
        image_path = os.path.join(clean_images_path, filename) 
    
        input_img = torch.from_numpy(np.array(pil_loader(image_path)).astype(np.float32)).permute(2, 0, 1).unsqueeze(0) / 255.0
        preprocess = transforms.Compose([
            transforms.Resize(256)
        ])
        input_img = preprocess(input_img)
        input_img= input_img.to(device=device)
        new_tokens = tokenizer.encode(input_img)
        new_tokens =  torch.cat([t.squeeze(0) for t in new_tokens], dim=0)
        
        score_dict = watermark_detector.detect(tokenized_text = new_tokens)
        z_score.append(score_dict["z_score"])
        true_label.append(0)
        print(f"[clean] {filename}: z-score = {score_dict['z_score']:.4f}")
        
    fpr, tpr, threshold = metrics.roc_curve(true_label, z_score)
    auc = metrics.auc(fpr, tpr)
    acc = np.max(1 - (fpr + (1 - tpr))/2)
    print(f"Threshold: {threshold[np.where(fpr<.01)[0][-1]]}")
    low = tpr[np.where(fpr<.01)[0][-1]]
    
    print(f'auc: {auc}, acc: {acc}, TPR@1%FPR: {low}')
    
    
if __name__ == "__main__":

    parser = argparse.ArgumentParser("Args")
    parser.add_argument("--watermarked_dir", type=str)
    parser.add_argument("--clean_dir", type=str)
    
    print(parser)
    
    args = parser.parse_args()
    
    main(args)
    