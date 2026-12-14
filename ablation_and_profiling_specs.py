"""Experimental configurations for Tables I, II, IV, V, VI and profiling helpers for Tables VIII & IX.

This file specifies the exact merge layer, token budgets, schedules, component-ablation
settings (Table V), and latency/memory measurement protocol (Tables VIII & IX) used in
the manuscript, without bundling third-party backbone or evaluation harness code.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, Iterable, List, Tuple

import numpy as np
import torch

from slg_tome import SLGToMeConfig, SLGToMeProfiler


# Table I: Static visual-token retention budgets (50%, 33.3%, 25%, 16.7%, 10%).
TABLE1_STATIC_CONFIGS: Dict[str, SLGToMeConfig] = {
    "retain_50pct": SLGToMeConfig(merge_layer=4, merge_ratio=0.50, schedule="static", alpha=1.0, beta=0.8),
    "retain_33pct": SLGToMeConfig(merge_layer=4, merge_ratio=0.667, schedule="static", alpha=1.0, beta=0.8),
    "retain_25pct": SLGToMeConfig(merge_layer=4, merge_ratio=0.75, schedule="static", alpha=1.0, beta=0.8),
    "retain_17pct": SLGToMeConfig(merge_layer=4, merge_ratio=0.833, schedule="static", alpha=1.0, beta=0.8),
    "retain_10pct": SLGToMeConfig(merge_layer=4, merge_ratio=0.90, schedule="static", alpha=1.0, beta=0.8),
}

# Table II: Timestep-adaptive cosine schedule with r_max = 0.75.
TABLE2_COSINE_CONFIG = SLGToMeConfig(
    merge_layer=4,
    schedule="cosine",
    r_min=0.0,
    r_max=0.75,
    alpha=1.0,
    beta=0.8,
    decider_type="prompt",
    merge_mode="average",
)

# Table V: Component-wise ablation at 25% visual-token retention (l* = 4, r = 0.75).
TABLE5_ABLATION_CONFIGS: Dict[str, SLGToMeConfig] = {
    # Reference: D3ToM (decoded-token deciders, no local cue, additive merging)
    "ref_d3tom": SLGToMeConfig(
        merge_layer=4, merge_ratio=0.75, alpha=1.0, beta=0.0, decider_type="decoded", merge_mode="additive"
    ),
    # (A) Decider x Local cue (with count-normalized averaging)
    "A1_decoded_no_local_avg": SLGToMeConfig(
        merge_layer=4, merge_ratio=0.75, alpha=1.0, beta=0.0, decider_type="decoded", merge_mode="average"
    ),
    "A2_decoded_local_avg": SLGToMeConfig(
        merge_layer=4, merge_ratio=0.75, alpha=1.0, beta=0.8, decider_type="decoded", merge_mode="average"
    ),
    "A3_prompt_no_local_avg": SLGToMeConfig(
        merge_layer=4, merge_ratio=0.75, alpha=1.0, beta=0.0, decider_type="prompt", merge_mode="average"
    ),
    "A4_full_slg_tome": SLGToMeConfig(
        merge_layer=4, merge_ratio=0.75, alpha=1.0, beta=0.8, decider_type="prompt", merge_mode="average"
    ),
    # (B) Merging operator (same prompt + local keep set)
    "B1_hard_drop": SLGToMeConfig(
        merge_layer=4, merge_ratio=0.75, alpha=1.0, beta=0.8, decider_type="prompt", merge_mode="drop"
    ),
    "B2_additive": SLGToMeConfig(
        merge_layer=4, merge_ratio=0.75, alpha=1.0, beta=0.8, decider_type="prompt", merge_mode="additive"
    ),
    # (C) Without global guidance (local distinctiveness only)
    "C1_local_only": SLGToMeConfig(
        merge_layer=4, merge_ratio=0.75, alpha=0.0, beta=0.8, decider_type="none", merge_mode="average"
    ),
}

# Table VI: Schedule ablation at matched average retention budgets (50% and 33%).
TABLE6_SCHEDULE_CONFIGS: Dict[str, SLGToMeConfig] = {
    "linear_50pct": SLGToMeConfig(merge_layer=4, merge_ratio=0.50, schedule="linear", alpha=1.0, beta=0.8),
    "cosine_50pct": SLGToMeConfig(merge_layer=4, merge_ratio=0.50, schedule="cosine", alpha=1.0, beta=0.8),
    "linear_33pct": SLGToMeConfig(merge_layer=4, merge_ratio=0.667, schedule="linear", alpha=1.0, beta=0.8),
    "cosine_33pct": SLGToMeConfig(merge_layer=4, merge_ratio=0.667, schedule="cosine", alpha=1.0, beta=0.8),
}


def profile_queries(
    run_single_query: Callable[[object, SLGToMeConfig], None],
    queries: Iterable[object],
    config: SLGToMeConfig,
    device: str = "cuda:0",
    warmup: int = 3,
) -> Dict[str, object]:
    """Measure mean/P90 per-query latency, peak GPU memory, and CUDA-event overhead (Tables VIII & IX)."""
    query_list = list(queries)
    profiler = SLGToMeProfiler(enabled=config.profile)
    config.profiler = profiler

    for q in query_list[: min(warmup, len(query_list))]:
        run_single_query(q, config)

    profiler.reset()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    latencies_s: List[float] = []
    for q in query_list:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        run_single_query(q, config)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies_s.append(time.perf_counter() - t0)

    mean_lat = float(np.mean(latencies_s))
    p90_lat = float(np.percentile(latencies_s, 90))
    peak_mem_gb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if torch.cuda.is_available() else 0.0

    summary: Dict[str, object] = {
        "num_queries": len(query_list),
        "mean_latency_s": round(mean_lat, 4),
        "p90_latency_s": round(p90_lat, 4),
        "peak_memory_gb": round(peak_mem_gb, 3),
    }
    if profiler.enabled and query_list:
        totals_ms = profiler.summary_ms()
        per_query_ms = {k: round(v / len(query_list), 3) for k, v in totals_ms.items()}
        summary["merging_overhead_ms_per_query"] = per_query_ms
        summary["merging_overhead_share_pct"] = {
            k: round((v / (mean_lat * 1000.0)) * 100.0, 2) if mean_lat > 0 else 0.0
            for k, v in per_query_ms.items()
        }
    return summary
