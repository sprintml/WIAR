import os
import os.path as osp
import torch, torchvision
from torch import Tensor as T
import transformers
import json

import PIL.Image as PImage, PIL.ImageDraw as PImageDraw


import argparse
from tqdm import tqdm
from extended_watermark_processor import WatermarkLogitsProcessor
from extended_watermark_processor import WatermarkDetector
from transformers import LogitsProcessor,LogitsProcessorList
from sklearn import metrics
import demo_util

from PIL import Image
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
    rar_model_size =  args.model_architecture
    
    print(f"Using model size {rar_model_size}!", flush=True)
    
    config = demo_util.get_config("configs/training/generator/rar.yaml")
    config.experiment.generator_checkpoint = f"model_checkpoints/models/rar/{rar_model_size}.bin"
    config.model.generator.hidden_size = {"rar_b": 768, "rar_l": 1024, "rar_xl": 1280, "rar_xxl": 1408}[rar_model_size]
    config.model.generator.num_hidden_layers = {"rar_b": 24, "rar_l": 24, "rar_xl": 32, "rar_xxl": 40}[rar_model_size]
    config.model.generator.num_attention_heads = 16
    config.model.generator.intermediate_size = {"rar_b": 3072, "rar_l": 4096, "rar_xl": 5120, "rar_xxl": 6144}[rar_model_size]


    device = "cuda"
    # maskgit-vq as tokenizer
    tokenizer = create_pretrained_tokenizer(config)
    generator = demo_util.get_rar_generator(config)
    tokenizer.to(device)
    generator.to(device)


    if rar_model_size == "rar_b":
        guidance_scale=16.0
        guidance_decay="constant"
        guidance_scale_pow=2.75
        randomize_temperature=1.0
        softmax_temperature_annealing=False
        num_sample_steps=8
    if rar_model_size == "rar_l":
        guidance_scale=15.5
        guidance_decay="constant"
        guidance_scale_pow=2.5
        randomize_temperature=1.02
        softmax_temperature_annealing=False
        num_sample_steps=8
    if rar_model_size == "rar_xl":
        guidance_scale=6.9
        guidance_decay="constant"
        guidance_scale_pow=1.5
        randomize_temperature=1.02
        softmax_temperature_annealing=False
        num_sample_steps=8
    if rar_model_size == "rar_xxl":
        guidance_scale=8.0
        guidance_decay="constant"
        guidance_scale_pow=1.2
        randomize_temperature=1.02
        softmax_temperature_annealing=False
        num_sample_steps=8
    
    generator.eval()
    tokenizer.eval()



    vocab_size = 1024
    watermark_processor = WatermarkLogitsProcessor(vocab=list(range(vocab_size)),
                                                gamma=0.25,
                                                delta=2.0,
                                                seeding_scheme="selfhash") #equivalent to `ff-anchored_minhash_prf-4-True-15485863`

    output_directory = args.output_dir + f"/{rar_model_size}"

    if not "clean" in output_directory:
        logits_processor = LogitsProcessorList([watermark_processor])

    else:
        logits_processor = None

    os.makedirs(output_directory, exist_ok=True)
    
    json_file = output_directory + "/labels.json"

    image_labels = {}
        
    for i in tqdm(range(args.start, args.end), desc="Generating Images in Batches", unit="Label"):

        labels = [i for _ in range(args.num_images_per_class)]
        if not isinstance(labels, torch.Tensor):
            labels = torch.LongTensor(labels).to(device)
        
        tokens = generator.generate(condition=labels,
                                            n_samples_per_class=1,
                                            guidance_scale=guidance_scale,
                                            guidance_decay=guidance_decay,
                                            guidance_scale_pow=guidance_scale_pow,
                                            randomize_temperature=randomize_temperature,
                                            softmax_temperature_annealing=softmax_temperature_annealing,
                                            num_sample_steps=num_sample_steps,
                                            logits_processor = logits_processor
                                            )
        
        generated_image = tokenizer.decode_tokens(
            tokens.view(tokens.shape[0], -1)
        )
        
        for num, (image, label) in enumerate(zip(generated_image, labels)):
            
            image = torch.clamp(image, 0.0, 1.0).unsqueeze(0)
            image = (image * 255.0).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()[0]
            image = Image.fromarray(image)
            
            image_num = num + args.num_images_per_class * i

            image_name = f"{image_num}_{label}.png"
            
            image_path = os.path.join(output_directory, image_name)

            image_labels[image_name] = int(label)

            image.save(image_path)
            
    with open(json_file, "w") as f:
        json.dump(image_labels, f, indent=4)
    print(f"Saved {len(image_labels)} images and updated {json_file}.")

    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser("Args")
    parser.add_argument("--model_architecture", type=str, default="rar_b", choices=["rar_b", "rar_l", "rar_xl", "rar_xxl"])
    parser.add_argument("--output_dir", type=str, default="rar-b/watermarked")
    parser.add_argument("--num_images_per_class", type=int, default=10)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=1000)

    print(parser)
    
    args = parser.parse_args()
    
    main(args)