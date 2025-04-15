<div align="center">

# Hallucination Detection, Quantification & Mitigation in Text-to-Image Diffusion Models

**Locating where Stable Diffusion "makes things up" using its own cross-attention, and a LoRA objective designed to make it do less of it.**

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](#getting-started)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Diffusers](https://img.shields.io/badge/🤗_Diffusers-Stable_Diffusion_v1.4-FFD21E)](https://huggingface.co/CompVis/stable-diffusion-v1-4)
[![PEFT](https://img.shields.io/badge/🤗_PEFT-LoRA-FFD21E)](https://github.com/huggingface/peft)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**Report (PDF)**](docs/report.pdf) · [**Detection notebook**](notebooks/01_hallucination_detection.ipynb) · [**Fine-tuning notebook**](notebooks/02_lora_finetuning.ipynb)

</div>

---

## Overview

Text-to-image (T2I) diffusion models produce fluent, photorealistic images that often **do not match the prompt**:
objects go missing, attributes attach to the wrong object, and content appears that nobody asked for. This
project treats those failures as *hallucinations* and tackles them in two stages:

| Stage | What it does |
|---|---|
| **1 · Detect & quantify** | Hooks into every U-Net cross-attention layer during sampling and aggregates the maps across layers and denoising steps into **per-token grounding maps** and a **grounding field** $G(x,y)$: the share of attention at each location that goes to the prompt's words. Misplaced token maps and low-$G$ regions are flagged as likely hallucinations. |
| **2 · Mitigate** | Turns the same signal into a **grounding loss** on the cross-attention probabilities and fine-tunes the cross-attention projections of **Stable Diffusion v1.4** with **LoRA**. |

Neither stage needs human annotation, a VQA model or an external detector: the signal comes from the diffusion model itself.

## Detection results

Each row shows the generated image (left) and the cross-attention map of every prompt token (right).
Bright means strongly grounded. All images come from Stable Diffusion v1.4 with seed `8888`.

<table>
<tr>
<td width="22%"><img src="assets/detection/green_fire.jpg" width="100%"></td>
<td>
<b>Attribute leakage.</b> <i>“A green-colored fire burning under a blue sky during sunset.”</i><br>
The token <b>green</b> attends to the <b>sky</b>, not the fire, so the fire is rendered orange and the sky turns green.
<img src="assets/detection/green_fire_attn.jpg" width="100%">
</td>
</tr>
<tr>
<td><img src="assets/detection/elephant_eagle.jpg" width="100%"></td>
<td>
<b>Object omission.</b> <i>“An elephant standing on top of a flying eagle.”</i><br>
<b>elephant</b> is sharply grounded, while <b>eagle</b> has only a weak, scattered response. The eagle is effectively missing and the relation is never realised.
<img src="assets/detection/elephant_eagle_attn.jpg" width="100%">
</td>
</tr>
<tr>
<td><img src="assets/detection/seven_cats.jpg" width="100%"></td>
<td>
<b>Counting failure.</b> <i>“Draw exactly seven cats sitting on a red sofa, no more, no less.”</i><br>
Five cats are generated. The count token gets no localised attention.
<img src="assets/detection/seven_cats_attn.jpg" width="100%">
</td>
</tr>
</table>

More examples (garbled text rendering, a long compositional prompt, out-of-distribution object combinations) are in
[`notebooks/01_hallucination_detection.ipynb`](notebooks/01_hallucination_detection.ipynb).

## Method

### 1. Cross-attention grounding maps (detection)

At each denoising step, each cross-attention layer $l$ of the U-Net produces a map
$A^{(l)}(x, y, t)$: how strongly latent position $(x, y)$ attends to prompt token $t$.
These maps are captured during sampling (Prompt-to-Prompt-style attention control) and aggregated:

$$
\bar{A}(x,y,t) = \frac{1}{S\,L}\sum_{s=1}^{S}\sum_{l=1}^{L} A^{(l)}_s(x,y,t), \qquad
G(x,y) = \sum_{t \in C} \bar{A}(x,y,t)
$$

- **Per-token maps** $\bar{A}(\cdot,\cdot,t)$ show *where* each word landed. Misplaced or diffuse maps indicate omission and attribute leakage. These are what the detection notebook renders.
- **The grounding field** $G(x,y) = \sum_{t \in C} \bar{A}(x,y,t) \in [0,1]$ sums over the *content* tokens $C$, which excludes `<|startoftext|>` (an attention sink) and the end/padding tokens. It measures how much of the attention at each location is spent on the prompt's words. Low-$G$ regions are ungrounded and are candidate spurious additions. Notebook 03 summarises $G$ as *mean grounding* and *ungrounded fraction* ($G < 0.5$).
- Summing over **all** tokens would be useless: the attention is a softmax over tokens, so that sum is identically 1. This is why $C$ has to exclude some tokens.

### 2. Grounding loss + LoRA (mitigation)

During training, a custom attention processor records the cross-attention probabilities $A^{(l)}$ of every `attn2` layer
at 16×16 and 32×32. The loss penalises the attention that does **not** go to the caption's content tokens:

$$
G^{(l)}(x,y) = \sum_{t \in C} A^{(l)}(x,y,t), \qquad
\mathcal{L}_{\text{ground}} = \frac{1}{L}\sum_{l} \operatorname{mean}_{x,y}\big(1 - G^{(l)}\big), \qquad
\mathcal{L} = \lVert \hat{\epsilon}_\theta(z_t, t, c) - \epsilon \rVert_2^2 + \lambda\,\mathcal{L}_{\text{ground}}
$$

$\mathcal{L}_{\text{ground}}$ is differentiable through the softmax with respect to `to_q`/`to_k`. Only LoRA adapters on the
cross-attention projections are trained. The rest of the model stays frozen:

| Setting | Value |
|---|---|
| Base model | `CompVis/stable-diffusion-v1-4` |
| LoRA targets | `attn2.to_q`, `attn2.to_k`, `attn2.to_v` (cross-attention only) |
| Rank / α / dropout | 4 / 16 / 0.1 |
| Loss weight λ | 0.1 |
| Optimiser | AdamW, lr = 1e-4, batch 4 × 4 accumulation, fp16 autocast |
| Data | Flickr30k image–caption pairs (subset, preprocessed to 512×512) |

> **Why the loss acts on attention, not on the prediction.** Masking the U-Net prediction with
> $M = 1 - \operatorname{clip}(\sum_t \operatorname{softmax}_t A, 0, 1)$ does not work: a softmax summed over all of its tokens is
> exactly 1, so the mask is identically zero. Even with a non-trivial mask, shrinking the predicted noise would fight the
> denoising target. The [report](docs/report.pdf) discusses this in more detail.

The report also discusses drawing the forward-process noise from intermediate features instead of using Gaussian noise.
That would break the Gaussian assumptions that DDPM training and sampling rely on, so it is kept as a future-work idea
and is not implemented.

## Repository structure

```
.
├── notebooks/
│   ├── 01_hallucination_detection.ipynb   # cross-attention capture, aggregation, per-token grounding maps
│   ├── 02_lora_finetuning.ipynb           # LoRA fine-tuning with the cross-attention grounding loss
│   └── 03_inference_with_lora.ipynb       # grounding metrics: base model vs. merged LoRA adapter
├── scripts/
│   └── prepare_flickr30k.py               # download and cache a Flickr30k subset as a .pt file
├── src/
│   ├── attention_utils.py                 # grounding field, coverage metrics, attention capture + grounding loss
│   └── ptp_utils.py                       # sampling loop with attention control (adapted from Prompt-to-Prompt)
├── assets/detection/                      # figures used in this README
├── docs/
│   ├── report.pdf                         # project report
│   └── report/report.tex                  # report source (figures come from assets/detection/)
├── requirements.txt                       # env for fine-tuning / data prep
└── requirements-detection.txt             # env for attention analysis (legacy diffusers API)
```

## Getting started

A CUDA GPU is recommended (about 12 GB is enough for the detection notebooks with `LOW_RESOURCE = True`).

```bash
git clone https://github.com/OmKumar2004/TTI_Hallucination_detection_mitigation.git
cd TTI_Hallucination_detection_mitigation
```

**Detection and inference** (`notebooks/01`, `notebooks/03`): `src/ptp_utils.py` patches the legacy diffusers
`CrossAttention` module, so these notebooks use their own environment:

```bash
python -m venv .venv-detect && source .venv-detect/bin/activate
pip install -r requirements-detection.txt
jupyter notebook notebooks/01_hallucination_detection.ipynb
```

**Fine-tuning** (`notebooks/02`):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Cache a Flickr30k subset (writes data/flickr30k_subset.pt)
python scripts/prepare_flickr30k.py --split "test[:1%]" --out data/flickr30k_subset.pt

# 2. Train (writes the adapter to checkpoints/lora_hallucination/)
jupyter notebook notebooks/02_lora_finetuning.ipynb
```

Then open `notebooks/03_inference_with_lora.ipynb`. It measures grounding on a fixed set of prompts and seeds with the base
model, merges the adapter (scaled by α/r), and repeats the measurement.

> Training needs a CUDA GPU with roughly 16–24 GB at batch size 4. Gradient checkpointing must stay off, because the
> grounding loss needs gradients through the recorded attention maps.

> If the Hugging Face Hub asks for authentication when it downloads Stable Diffusion, run `huggingface-cli login` once.

## Project status

- **Detection.** Complete, with the qualitative results shown above.
- **Mitigation.** The grounding loss, attention capture, LoRA training loop and evaluation notebook are implemented.
  Showing a measurable reduction in hallucination needs extensive fine-tuning: much more image–caption data, long
  training runs and sweeps over λ and the LoRA rank. The next steps are to train at that scale, compare grounding metrics
  against the base model (notebook 03), and add an external prompt-fidelity check (VQA / scene-graph or human ratings)
  and an image-quality check (FID).

## Acknowledgements

- Attention-control utilities are adapted from Google's [Prompt-to-Prompt](https://github.com/google/prompt-to-prompt) (Apache-2.0).
- Built on [Diffusers](https://github.com/huggingface/diffusers), [PEFT](https://github.com/huggingface/peft) and the [Flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k) dataset.

## License

Released under the [MIT License](LICENSE). Files adapted from Prompt-to-Prompt keep their original Apache-2.0 notice.
