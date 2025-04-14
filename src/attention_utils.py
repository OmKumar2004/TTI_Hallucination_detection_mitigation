"""Cross-attention grounding: capture, grounding maps, and the grounding loss used for LoRA fine-tuning.

Notation (see docs/report.pdf):
    A^{(l)}(x, y, t)  cross-attention probability from latent position (x, y) to prompt token t in layer l.
                      It is a softmax over all 77 token slots, so sum_t A^{(l)}(x, y, t) = 1.
    C                 the *content* tokens of the prompt, i.e. every token except <|startoftext|>
                      (an attention sink in Stable Diffusion) and <|endoftext|> / padding.
    G(x, y)           = sum_{t in C} A(x, y, t), the share of attention at (x, y) spent on prompt words.
                      G lies in [0, 1] and is *not* constant, because C is a strict subset of the tokens.
    M(x, y)           = 1 - G(x, y), the ungrounded share of attention at (x, y).

Contents
    content_token_mask        -- boolean mask of content tokens, from tokenizer ids
    content_token_indices     -- indices of content tokens for a single prompt string
    grounding_map             -- G from an aggregated [H, W, T] attention map (inference / analysis)
    grounding_coverage        -- scalar summaries of G (mean grounding, ungrounded area fraction)
    CrossAttentionStore       -- holds attention probabilities captured during a U-Net forward pass
    GroundingAttnProcessor    -- diffusers attention processor that records cross-attention probabilities
    set_grounding_processors  -- installs GroundingAttnProcessor on every cross-attention (attn2) layer
    grounding_loss            -- L_ground = mean_{l, x, y} M^{(l)}(x, y), differentiable w.r.t. to_q / to_k

This module only depends on torch, so it can be imported from both the legacy-diffusers environment used for
analysis (notebooks 01 and 03) and the recent-diffusers environment used for training (notebook 02).
"""

from typing import Dict, List, Optional, Sequence

import torch


########################################
# Token bookkeeping
########################################

def content_token_mask(input_ids: torch.Tensor, bos_token_id: int, eos_token_id: int,
                       attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Boolean mask [B, T] that is True for prompt words and False for <sot>, <eot> and padding.

    The CLIP tokenizer used by Stable Diffusion pads with <|endoftext|>, so excluding the eos id also
    excludes padding. ``attention_mask`` is applied as well when it is given.
    """
    mask = (input_ids != bos_token_id) & (input_ids != eos_token_id)
    if attention_mask is not None:
        mask &= attention_mask.bool()
    return mask


def content_token_indices(tokenizer, prompt: str) -> List[int]:
    """Positions of the content tokens of ``prompt`` in the 77-slot text-encoder sequence."""
    ids = tokenizer.encode(prompt)  # [<sot>, w_1, ..., w_n, <eot>]
    return list(range(1, len(ids) - 1))


########################################
# Inference-time analysis
########################################

def grounding_map(attention_maps: torch.Tensor, token_indices: Sequence[int]) -> torch.Tensor:
    """Grounding field G(x, y) from an aggregated cross-attention tensor.

    Args:
        attention_maps: [H, W, T] cross-attention probabilities, already averaged over heads, layers and
            denoising steps (e.g. the output of ``aggregate_attention`` in notebooks 01 / 03).
        token_indices: content-token positions (``content_token_indices``).

    Returns:
        [H, W] tensor in [0, 1]. Do not min-max normalise it before computing coverage: its absolute value
        is the meaningful quantity (the share of attention that went to prompt words).
    """
    return attention_maps[..., list(token_indices)].sum(dim=-1).clamp(0.0, 1.0)


def grounding_coverage(grounding: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    """Scalar summaries of a grounding field G.

    mean_grounding     -- mean_{x,y} G(x, y); higher means more of the image is explained by the prompt
    ungrounded_frac    -- fraction of positions with G < threshold; candidate regions for spurious content
    """
    return {
        "mean_grounding": grounding.mean().item(),
        "ungrounded_frac": (grounding < threshold).float().mean().item(),
    }


########################################
# Training-time capture (diffusers >= 0.20)
########################################

class CrossAttentionStore:
    """Collects cross-attention probabilities for one U-Net forward pass.

    Call ``clear()`` before every forward pass. Captured tensors keep their autograd graph, so do not enable
    gradient checkpointing on the U-Net: re-entrant checkpointing runs the first forward pass without grad,
    and the stored maps would then carry no gradient.
    """

    def __init__(self, max_resolution: int = 32):
        # Only layers whose latent resolution is <= max_resolution are kept (16x16 and 32x32 for SD v1 at
        # 512 px). The 64x64 layers are skipped to save memory; they are also the noisiest maps.
        self.max_pixels = max_resolution ** 2
        self.maps: List[torch.Tensor] = []

    def clear(self):
        self.maps = []

    def add(self, probs: torch.Tensor, heads: int):
        # probs: [B * heads, HW, T]  ->  [B, heads, HW, T]
        if probs.shape[1] <= self.max_pixels:
            self.maps.append(probs.reshape(-1, heads, probs.shape[1], probs.shape[2]))


class GroundingAttnProcessor:
    """Plain (non-fused) attention processor that also records the attention probabilities.

    It reproduces diffusers' ``AttnProcessor`` and is installed only on cross-attention layers. The fused
    scaled-dot-product kernel never materialises the probabilities, so it cannot be used where they are needed.
    """

    def __init__(self, store: CrossAttentionStore):
        self.store = store

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None,
                 *args, **kwargs):
        residual = hidden_states

        if getattr(attn, "spatial_norm", None) is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        if getattr(attn, "group_norm", None) is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        is_cross = encoder_hidden_states is not None
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif getattr(attn, "norm_cross", None):
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attention_probs = attn.get_attention_scores(query, key, attention_mask)  # [B * heads, HW, T]
        if is_cross:
            self.store.add(attention_probs, attn.heads)

        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        hidden_states = attn.to_out[0](hidden_states)  # linear projection
        hidden_states = attn.to_out[1](hidden_states)  # dropout

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if getattr(attn, "residual_connection", False):
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / getattr(attn, "rescale_output_factor", 1.0)
        return hidden_states


def set_grounding_processors(unet, store: CrossAttentionStore) -> int:
    """Install ``GroundingAttnProcessor`` on every cross-attention layer (``attn2``) of a diffusers U-Net.

    Self-attention layers keep their existing processor. Call this before wrapping the U-Net with PEFT.
    Returns the number of layers patched.
    """
    processors = dict(unet.attn_processors)
    patched = 0
    for name in processors:
        if ".attn2." in name:
            processors[name] = GroundingAttnProcessor(store)
            patched += 1
    unet.set_attn_processor(processors)
    return patched


def grounding_loss(store: CrossAttentionStore, content_mask: torch.Tensor) -> torch.Tensor:
    """L_ground = mean over captured layers, batch and positions of M(x, y) = 1 - G(x, y).

    Args:
        store: filled by a forward pass of a U-Net patched with ``set_grounding_processors``.
        content_mask: [B, T] boolean mask from ``content_token_mask``.

    Gradients flow through the attention probabilities into to_q / to_k (and their LoRA adapters).
    """
    if not store.maps:
        raise RuntimeError("No cross-attention maps were captured. Was set_grounding_processors called, and "
                           "was store.clear() called before (not after) the forward pass?")
    weights = content_mask.float()[:, None, None, :]  # [B, 1, 1, T]
    per_layer = []
    for probs in store.maps:  # [B, heads, HW, T]
        g = (probs.float() * weights).sum(dim=-1).mean(dim=1)  # [B, HW], averaged over heads
        per_layer.append((1.0 - g).mean())
    return torch.stack(per_layer).mean()
