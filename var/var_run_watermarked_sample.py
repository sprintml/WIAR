import sys
import os
import json
import torch
import torchvision
import random
import numpy as np
import PIL.Image as PImage
import sys
import os

sys.path.append("./VAR")
sys.path.append("../rar")

from omegaconf import open_dict
from hydra import initialize, compose
from src.models import GeneralVARWrapper
from extended_watermark_processor import WatermarkLogitsProcessor, WatermarkDetector
from transformers import LogitsProcessorList

import numpy as np
from omegaconf import open_dict
from hydra import initialize, compose

import torch
import torch.nn as nn
from torch import Tensor as T
from src.models import GeneralVARWrapper
from typing import Tuple, List

from itertools import product
from tqdm import tqdm
import pandas as pd

from src import (
    gen_models,
)

import transformers
from extended_watermark_processor import WatermarkLogitsProcessor
from extended_watermark_processor import WatermarkDetector
from transformers import LogitsProcessor,LogitsProcessorList

def normalize_01_into_pm1(x):
    return x.add(x).add(-1)

def denormalize_pm1_into_01(x):
    return x.add(1).div(2)

def pil_loader(path):
    with open(path, 'rb') as f:
        img: PImage.Image = PImage.open(f).convert('RGB')
    return img

def get_model(model: str, split: str) -> GeneralVARWrapper:
    with initialize(config_path="var_conf"):
        config = compose("config").cfg
        dataset_cfg = compose("dataset/imagenet").dataset
        model_cfg = compose(f"model/{model}").model
    with open_dict(dataset_cfg):
        dataset_cfg.split = split
    with open_dict(model_cfg):
        model_cfg.device = "cuda"
        model_cfg.seed = config.seed
    return gen_models[model_cfg.name](config, model_cfg, dataset_cfg)

def main(idx_gen):
    MODELS = ["var_30", "var_24", "var_20", "var_16"]
    for model_name in MODELS:
        model = get_model(model_name, "val")
        vocab_size = model.tokenizer.vocab_size
        model.generator.eval()
        model.tokenizer.eval()
        t = torchvision.transforms.ToPILImage()
        device = "cuda"
        
        classes = torch.tensor([1], device=device)

        watermark_processor = WatermarkLogitsProcessor(
            vocab=list(range(vocab_size)),
            gamma=0.25,
            delta=6.0,
            seeding_scheme="selfhash"
        )

        tokens, images = model.generate_image(f"{model_name}/watermarked", classes = classes, idx_gen=1, n_samples_per_class=1, logits_processor=LogitsProcessorList([watermark_processor]))
        tokens = tokens[0]
        images = torch.cat(images)
        
        output_dir = f"output/{model_name}/watermarked"
        os.makedirs(output_dir, exist_ok=True)

        for i in range(images.shape[0]):
            img_path = os.path.join(output_dir, f"{i}.png")
            t(images[i]).save(img_path)

            input_img = normalize_01_into_pm1(torchvision.transforms.ToTensor()(pil_loader(img_path))).unsqueeze(0).to(device=device)
            new_tokens = model.tokenizer.img_to_idxBl(input_img, model.generator.patch_nums)
            new_tokens = torch.cat([t.squeeze(0) for t in new_tokens], dim=0)
            
            t_gen = tokens[i].to('cpu')
            t_vq = new_tokens.to('cpu')
            matches = (t_gen == t_vq)
            agreement_percentage = matches.float().mean().item() * 100  
            
            print(f"Image {i}: Agreement {agreement_percentage:.2f}%")

            watermark_detector = WatermarkDetector(
                vocab=list(range(vocab_size)),
                gamma=0.25,
                seeding_scheme="selfhash",
                device="cuda",
                tokenizer=None,
                z_threshold=4.0,
                normalizers=[],
                ignore_repeated_ngrams=True
            )

            score_dict = watermark_detector.detect(tokenized_text=new_tokens[-256:])
            print(score_dict)
            score_path = os.path.join(output_dir, "scores_dict")
            os.makedirs(score_path, exist_ok=True)
            with open(os.path.join(score_path, f"{i}.json"), "w") as f:
                    json.dump({k: (v.tolist() if isinstance(v, torch.Tensor) else v) for k, v in score_dict.items()}, f, indent=4)

            print(f"Saved score dict for image {i}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python script.py <idx_gen>")
        sys.exit(1)
    idx_gen = int(sys.argv[1])
    main(idx_gen)
