"""Download a subset of Flickr30k and cache it as a preprocessed tensor file.

Each sample is stored as a dict with:
    image          -- 3x512x512 float tensor normalised to [-1, 1] (Stable Diffusion VAE input range)
    input_ids      -- CLIP token ids (padded with <|endoftext|> / truncated to 77)
    attention_mask -- CLIP attention mask
    text           -- the caption (one of the 5 Flickr30k captions, chosen at random)

The resulting .pt file is consumed by notebooks/02_lora_finetuning.ipynb.

Usage:
    python scripts/prepare_flickr30k.py --split "test[:1%]" --out data/flickr30k_subset.pt
"""

import argparse
import os
import random

import torch
from datasets import load_dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import CLIPTokenizer


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="test[:1%]", help="HF datasets split expression for nlphuji/flickr30k")
    p.add_argument("--out", default="data/flickr30k_subset.pt", help="output .pt path")
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=0, help="seed for caption selection")
    p.add_argument("--model-id", default="CompVis/stable-diffusion-v1-4", help="checkpoint whose tokenizer is used")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    dataset = load_dataset("nlphuji/flickr30k", split=args.split, trust_remote_code=True)
    # Same tokenizer as the Stable Diffusion checkpoint that is fine-tuned in notebooks/02.
    tokenizer = CLIPTokenizer.from_pretrained(args.model_id, subfolder="tokenizer")
    transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # [0, 1] -> [-1, 1]
    ])

    processed = []
    for entry in tqdm(dataset, desc="Preprocessing", unit="sample"):
        caption = random.choice(entry["caption"])
        tokens = tokenizer(caption, padding="max_length", truncation=True, max_length=77, return_tensors="pt")
        processed.append({
            "image": transform(entry["image"].convert("RGB")),
            "input_ids": tokens["input_ids"].squeeze(0),
            "attention_mask": tokens["attention_mask"].squeeze(0),
            "text": caption,
        })

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(processed, args.out)
    print(f"Saved {len(processed)} samples to {args.out}")


if __name__ == "__main__":
    main()
