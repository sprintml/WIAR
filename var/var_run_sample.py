import sys
import os

sys.path.append("./VAR")
sys.path.append("../rar")

import numpy as np
import torch
from omegaconf import open_dict
from hydra import initialize, compose

import torch.nn as nn
from torch import Tensor as T
from src.models import GeneralVARWrapper

from itertools import product
from tqdm import tqdm
import pandas as pd

from src import (
    gen_models,
)

MODELS = ["var_16", "var_20", "var_24", "var_30"]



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

    model = gen_models[model_cfg.name](config, model_cfg, dataset_cfg)
    return model


def main():
    device = "cuda"
    for model_name in MODELS:
        model = get_model(model_name, "val")
        classes = torch.tensor([1], device=device)
        model.generate_image(f"{model_name}/clean", classes=classes, idx_gen=1, n_samples_per_class=1)


if __name__ == "__main__":
    main()