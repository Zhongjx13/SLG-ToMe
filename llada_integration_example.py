"""Minimal reference hook showing how SLG-ToMe plugs into a LaViDa (LLaDA) block.

This snippet illustrates only the layer-l* integration point corresponding to
Algorithm 1 in the paper. It is provided for peer-review verification alongside
`slg_tome.py`; the full backbone wrappers and evaluation scripts will be released
upon acceptance.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from slg_tome import SLGToMeConfig, compute_prompt_attention_score, slg_tome_merge


def llada_block_forward_with_slg_tome(
    block,
    x: torch.Tensor,
    visual_token_mask: Optional[torch.Tensor],
    decider_token_mask: Optional[torch.Tensor],
    timestep: int,
    max_timestep: int,
    config: SLGToMeConfig,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Reference forward pass of a single LLaDALlamaBlock with SLG-ToMe at layer l*."""
    x_normed = block.attn_norm(x)
    q = block.q_proj(x_normed)
    k = block.k_proj(x_normed)
    v = block.v_proj(x_normed)

    # 1. Standard bidirectional multi-head self-attention (with RoPE applied to q, k).
    merge_ratio = config.get_merge_ratio(timestep, max_timestep)
    should_merge = (
        block.layer_id == config.merge_layer_idx
        and visual_token_mask is not None
        and bool(visual_token_mask.any())
        and merge_ratio > 0.0
    )

    # Extract prompt-decider attention rows only at the merge layer l*.
    # `q_rope` and `k_rope` denote post-RoPE (B, H, N, D_head) tensors inside `block.attention`.
    att, q_rope, k_rope = block.attention_with_qk(q, k, v)
    decider_attn = (
        compute_prompt_attention_score(q_rope, k_rope, decider_token_mask)
        if (should_merge and decider_token_mask is not None and config.decider_type != "none")
        else None
    )

    # 2. Full-length attention residual first (Algorithm 1, line 5).
    y = x + block.dropout(att)

    # 3. Semantics-locality scoring, count-normalized soft merge, and physical pruning (lines 6-17).
    if should_merge:
        y, _, visual_token_mask, decider_token_mask = slg_tome_merge(
            hidden_states=y,
            visual_token_mask=visual_token_mask,
            decider_token_mask=decider_token_mask,
            config=config,
            merge_ratio=merge_ratio,
            decider_attn_per_batch=decider_attn,
        )

    # 4. Feed-forward network runs on the shortened sequence N_m (line 19).
    og_y = y
    y = block.ff_norm(y)
    y = block.act(block.ff_proj(y)) * block.up_proj(y)
    y = og_y + block.dropout(block.ff_out(y))

    return y, visual_token_mask, decider_token_mask
