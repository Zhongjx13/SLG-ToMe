"""Core implementation of SLG-ToMe (Semantics-Locality Guided Token Merging).

Reference implementation of Algorithm 1, Eqs. (3)-(15), and CUDA-event per-stage
overhead profiling (Table VIII) from:
"Efficient Diffusion Multimodal LLM Inference with Semantics-Locality Guided Token Merging"
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


class SLGToMeProfiler:
    """CUDA-event profiler for the five SLG-ToMe merging stages reported in Table VIII."""

    STAGES = (
        "attention_weight_extraction",
        "local_distinctiveness",
        "score_fusion_and_topk",
        "similarity_matching",
        "merging_and_gather",
    )

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._totals_ms: Dict[str, float] = {k: 0.0 for k in self.STAGES}
        self._pending_cuda: List[Tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self.steps_recorded: int = 0

    def reset(self) -> None:
        self._totals_ms = {k: 0.0 for k in self.STAGES}
        self._pending_cuda.clear()
        self.steps_recorded = 0

    @contextmanager
    def stage(self, name: str, device: Optional[torch.device] = None):
        if not self.enabled:
            yield
            return
        use_cuda = device is not None and device.type == "cuda" and torch.cuda.is_available()
        if use_cuda:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                yield
            finally:
                end.record()
                self._pending_cuda.append((name, start, end))
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                self._totals_ms[name] = self._totals_ms.get(name, 0.0) + (time.perf_counter() - t0) * 1000.0

    def flush(self) -> None:
        if not self._pending_cuda:
            return
        torch.cuda.synchronize()
        for name, start, end in self._pending_cuda:
            self._totals_ms[name] = self._totals_ms.get(name, 0.0) + float(start.elapsed_time(end))
        self._pending_cuda.clear()

    def summary_ms(self) -> Dict[str, float]:
        self.flush()
        summary = dict(self._totals_ms)
        summary["total_merging_overhead"] = sum(self._totals_ms.values())
        return summary


@dataclass
class SLGToMeConfig:
    """Hyperparameters for SLG-ToMe (defaults follow Section III-B & IV-C)."""

    merge_layer: int = 4                              # 1-indexed merge layer l*
    merge_ratio: float = 0.75                         # Static merge ratio r in [0, 1) (0.75 -> 25% retain)
    schedule: str = "static"                          # "static", "cosine", or "linear"
    r_min: Optional[float] = None                     # Lower bound for adaptive schedule
    r_max: Optional[float] = None                     # Upper bound for adaptive schedule
    alpha: float = 1.0                                # Global semantic attention weight
    beta: float = 0.8                                 # Local distinctiveness weight
    local_offsets: Tuple[int, ...] = (-2, -1, 1, 2)   # 1D neighborhood Delta (radius rho = 2)
    decider_type: str = "prompt"                      # "prompt", "decoded", or "none"
    merge_mode: str = "average"                       # "average" (count-normalized), "additive", or "drop"
    eps: float = 1e-6
    profile: bool = False
    profiler: Optional[SLGToMeProfiler] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.profile and self.profiler is None:
            self.profiler = SLGToMeProfiler(enabled=True)

    @property
    def merge_layer_idx(self) -> int:
        return self.merge_layer - 1

    def _resolve_schedule_bounds(self) -> Tuple[float, float]:
        if self.r_min is not None and self.r_max is not None:
            return self.r_min, self.r_max
        if self.r_max is not None:
            r_min = max(0.0, min(self.r_max, 2.0 * self.merge_ratio - self.r_max))
            return r_min, self.r_max
        if self.r_min is not None:
            r_max = max(self.r_min, min(0.99, 2.0 * self.merge_ratio - self.r_min))
            return self.r_min, r_max
        half_span = min(self.merge_ratio, 0.95 - self.merge_ratio, 0.25)
        return max(0.0, self.merge_ratio - half_span), min(0.99, self.merge_ratio + half_span)

    def get_merge_ratio(self, step: Optional[int] = None, total_steps: Optional[int] = None) -> float:
        """Compute step-dependent merge ratio r_t (Eq. 15).

        Denoising runs from t = T to 1, mapped to 0-indexed step in [0, T - 1],
        so progress p_t = (T - t) / (T - 1) = step / (total_steps - 1).
        """
        if self.schedule == "static" or step is None or total_steps is None or total_steps <= 1:
            return float(self.merge_ratio)

        p_t = max(0.0, min(1.0, float(step) / float(total_steps - 1)))
        r_min, r_max = self._resolve_schedule_bounds()
        if self.schedule == "cosine":
            factor = 0.5 * (1.0 - math.cos(math.pi * p_t))
        elif self.schedule == "linear":
            factor = p_t
        else:
            raise ValueError(f"Unsupported schedule: {self.schedule!r}")

        return max(0.0, min(0.9999, r_min + (r_max - r_min) * factor))


def minmax_normalize(scores: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Min-Max normalize a 1D tensor of visual token scores to [0, 1] (Eqs. 5 & 8)."""
    scores_f = scores.float()
    if scores_f.numel() == 0:
        return scores_f
    s_min = scores_f.min()
    s_max = scores_f.max()
    return (scores_f - s_min) / (s_max - s_min + eps)


def compute_prompt_attention_score(
    q: torch.Tensor,
    k: torch.Tensor,
    decider_mask: torch.Tensor,
    profiler: Optional[SLGToMeProfiler] = None,
) -> List[Optional[torch.Tensor]]:
    """Compute head-averaged attention summed over decider queries (Eqs. 3-4).

    Computes only the decider query rows (avoiding full O(N^2) attention materialization).
    """
    def _run() -> List[Optional[torch.Tensor]]:
        bsz = q.size(0)
        scale = 1.0 / math.sqrt(q.size(-1))
        outputs: List[Optional[torch.Tensor]] = []
        for b in range(bsz):
            dec_idx = torch.where(decider_mask[b])[0]
            if dec_idx.numel() == 0:
                outputs.append(None)
                continue
            q_dec = q[b].index_select(1, dec_idx)
            attn_scores = torch.matmul(q_dec, k[b].transpose(-2, -1)) * scale
            attn_probs = F.softmax(attn_scores, dim=-1, dtype=torch.float32)
            outputs.append(attn_probs.mean(dim=0).sum(dim=0))
        return outputs

    if profiler is not None and profiler.enabled:
        with profiler.stage("attention_weight_extraction", q.device):
            return _run()
    return _run()


def compute_local_distinctiveness(
    visual_states: torch.Tensor,
    offsets: Sequence[int] = (-2, -1, 1, 2),
) -> torch.Tensor:
    """Compute boundary-masked 1D sequential local distinctiveness (Eqs. 6-7).

    Invalid shifts at sequence boundaries are masked (no cyclic wrap-around),
    and distances are averaged over valid neighbors |N_rho(p)| and hidden dim d.
    """
    n_vis = visual_states.shape[0]
    device = visual_states.device
    if n_vis == 0:
        return torch.zeros(0, device=device, dtype=torch.float32)

    states_f = visual_states.float()
    score_accum = torch.zeros(n_vis, device=device, dtype=torch.float32)
    valid_counts = torch.zeros(n_vis, device=device, dtype=torch.float32)

    for delta in offsets:
        step = abs(int(delta))
        if step == 0 or step >= n_vis:
            continue
        if delta > 0:
            dist = (states_f[:-step] - states_f[step:]).abs().mean(dim=-1)
            score_accum[:-step] += dist
            valid_counts[:-step] += 1.0
        else:
            dist = (states_f[step:] - states_f[:-step]).abs().mean(dim=-1)
            score_accum[step:] += dist
            valid_counts[step:] += 1.0

    return score_accum / valid_counts.clamp_min(1.0)


def slg_tome_merge(
    hidden_states: torch.Tensor,
    visual_token_mask: torch.Tensor,
    decider_token_mask: Optional[torch.Tensor],
    config: SLGToMeConfig,
    merge_ratio: float,
    attn_weights: Optional[torch.Tensor] = None,
    decider_attn_per_batch: Optional[List[Optional[torch.Tensor]]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
    """Run SLG-ToMe scoring, count-normalized soft merging, and physical pruning (Algorithm 1).

    Operates on post-attention residual hidden states Y = X + Dropout(A) at merge layer l*.
    Non-visual tokens (including text and separator tokens) are never pruned or merged into.
    """
    bsz, seq_len, hidden_dim = hidden_states.shape
    device = hidden_states.device
    profiler = config.profiler if (config.profile and config.profiler is not None) else None
    if merge_ratio <= 0.0:
        return hidden_states, None, visual_token_mask, decider_token_mask

    uses_global = config.decider_type != "none" and config.alpha > 0.0
    uses_local = config.beta > 0.0 and len(config.local_offsets) > 0

    new_states_list: List[torch.Tensor] = []
    new_vis_masks: List[torch.Tensor] = []
    new_dec_masks: List[torch.Tensor] = []
    full_keep_mask = torch.ones((bsz, seq_len), device=device, dtype=torch.bool)
    any_merged = False

    for b in range(bsz):
        vis_mask_b = visual_token_mask[b]
        vis_idx = torch.where(vis_mask_b)[0]
        n_vis = int(vis_idx.numel())
        k_keep = int(math.floor((1.0 - merge_ratio) * n_vis))

        if n_vis == 0 or k_keep >= n_vis:
            new_states_list.append(hidden_states[b])
            new_vis_masks.append(vis_mask_b)
            if decider_token_mask is not None:
                new_dec_masks.append(decider_token_mask[b])
            continue
        k_keep = max(1, k_keep)

        # Step 1: Global semantic score S^global normalized over visual tokens V (Eqs. 3-5).
        s_global: Optional[torch.Tensor] = None
        if uses_global:
            raw_global: Optional[torch.Tensor] = None
            if decider_attn_per_batch is not None and decider_attn_per_batch[b] is not None:
                raw_global = decider_attn_per_batch[b].index_select(0, vis_idx)
            elif attn_weights is not None and decider_token_mask is not None:
                dec_idx = torch.where(decider_token_mask[b])[0]
                if dec_idx.numel() > 0:
                    attn_avg = attn_weights[b].float().mean(dim=0)
                    raw_global = attn_avg.index_select(0, dec_idx).index_select(1, vis_idx).sum(dim=0)

            if raw_global is None:
                new_states_list.append(hidden_states[b])
                new_vis_masks.append(vis_mask_b)
                if decider_token_mask is not None:
                    new_dec_masks.append(decider_token_mask[b])
                continue
            s_global = minmax_normalize(raw_global, eps=config.eps)

        # Step 2: Local sequential distinctiveness S^local over visual tokens V (Eqs. 6-8).
        s_local: Optional[torch.Tensor] = None
        if uses_local:
            if profiler is not None:
                with profiler.stage("local_distinctiveness", device):
                    vis_states = hidden_states[b].index_select(0, vis_idx)
                    s_local = minmax_normalize(
                        compute_local_distinctiveness(vis_states, offsets=config.local_offsets), eps=config.eps
                    )
            else:
                vis_states = hidden_states[b].index_select(0, vis_idx)
                s_local = minmax_normalize(
                    compute_local_distinctiveness(vis_states, offsets=config.local_offsets), eps=config.eps
                )

        # Step 3: Fused score and Top-k keep set K, merge set M = V \ K (Eqs. 10-11).
        def _fuse_and_select() -> Tuple[torch.Tensor, torch.Tensor]:
            fused = torch.zeros(n_vis, device=device, dtype=torch.float32)
            if s_global is not None:
                fused = fused + config.alpha * s_global
            if s_local is not None:
                fused = fused + config.beta * s_local
            _, topk_rel = torch.topk(fused, k=k_keep, dim=-1)
            is_kept = torch.zeros(n_vis, device=device, dtype=torch.bool)
            is_kept.scatter_(0, topk_rel, True)
            return vis_idx.index_select(0, torch.where(is_kept)[0]), vis_idx.index_select(0, torch.where(~is_kept)[0])

        if profiler is not None:
            with profiler.stage("score_fusion_and_topk", device):
                kept_vis_abs, merge_vis_abs = _fuse_and_select()
        else:
            kept_vis_abs, merge_vis_abs = _fuse_and_select()

        any_merged = True
        y_b = hidden_states[b].clone()

        # Step 4: Cosine similarity matching within K (Eq. 11).
        dest: Optional[torch.Tensor] = None
        kept_feats: Optional[torch.Tensor] = None
        merge_feats: Optional[torch.Tensor] = None
        if merge_vis_abs.numel() > 0 and config.merge_mode != "drop":
            def _match() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                kf = y_b.index_select(0, kept_vis_abs)
                mf = y_b.index_select(0, merge_vis_abs)
                sim = torch.matmul(
                    F.normalize(mf.float(), p=2, dim=-1, eps=config.eps),
                    F.normalize(kf.float(), p=2, dim=-1, eps=config.eps).transpose(0, 1),
                )
                return sim.argmax(dim=-1), kf, mf

            if profiler is not None:
                with profiler.stage("similarity_matching", device):
                    dest, kept_feats, merge_feats = _match()
            else:
                dest, kept_feats, merge_feats = _match()

        # Step 5: Count-normalized soft merge (Eq. 12) and physical pruning (Eqs. 13-14).
        def _merge_and_gather() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
            if dest is not None and kept_feats is not None and merge_feats is not None:
                merged = kept_feats.float().clone()
                merged.index_add_(0, dest, merge_feats.float())
                if config.merge_mode == "average":
                    counts = torch.ones(kept_feats.shape[0], device=device, dtype=torch.float32)
                    counts.index_add_(0, dest, torch.ones(merge_feats.shape[0], device=device, dtype=torch.float32))
                    merged = merged / counts.unsqueeze(-1)
                y_b.index_copy_(0, kept_vis_abs, merged.to(y_b.dtype))

            keep_seq_mask = (~vis_mask_b).clone()
            keep_seq_mask[kept_vis_abs] = True
            keep_seq_idx = torch.where(keep_seq_mask)[0]
            return (
                y_b.index_select(0, keep_seq_idx),
                keep_seq_mask,
                vis_mask_b.index_select(0, keep_seq_idx),
                decider_token_mask[b].index_select(0, keep_seq_idx) if decider_token_mask is not None else None,
            )

        if profiler is not None:
            with profiler.stage("merging_and_gather", device):
                y_short, keep_seq_mask, vis_short, dec_short = _merge_and_gather()
        else:
            y_short, keep_seq_mask, vis_short, dec_short = _merge_and_gather()

        full_keep_mask[b] = keep_seq_mask
        new_states_list.append(y_short)
        new_vis_masks.append(vis_short)
        if dec_short is not None:
            new_dec_masks.append(dec_short)

    if not any_merged:
        return hidden_states, None, visual_token_mask, decider_token_mask

    if profiler is not None:
        profiler.steps_recorded += 1

    if bsz == 1:
        return (
            new_states_list[0].unsqueeze(0),
            full_keep_mask,
            new_vis_masks[0].unsqueeze(0),
            new_dec_masks[0].unsqueeze(0) if decider_token_mask is not None else None,
        )

    max_new_len = max(t.shape[0] for t in new_states_list)
    shortened = torch.zeros((bsz, max_new_len, hidden_dim), device=device, dtype=hidden_states.dtype)
    remapped_vis = torch.zeros((bsz, max_new_len), device=device, dtype=torch.bool)
    remapped_dec = (
        torch.zeros((bsz, max_new_len), device=device, dtype=torch.bool)
        if decider_token_mask is not None
        else None
    )
    for b in range(bsz):
        cur_len = new_states_list[b].shape[0]
        shortened[b, :cur_len] = new_states_list[b]
        remapped_vis[b, :cur_len] = new_vis_masks[b]
        if remapped_dec is not None:
            remapped_dec[b, :cur_len] = new_dec_masks[b]

    return shortened, full_keep_mask, remapped_vis, remapped_dec
