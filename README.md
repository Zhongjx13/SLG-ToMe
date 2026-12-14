# SLG-ToMe: Semantics–Locality Guided Token Merging (Peer-Review Core Release)

Core reference implementation for the manuscript:

> **Efficient Diffusion Multimodal LLM Inference with Semantics–Locality Guided Token Merging**

## Scope & Code Availability During Peer Review

To facilitate transparent peer review while the manuscript is under evaluation, this repository provides the **core implementation** of SLG-ToMe, including:
- The complete token merging algorithm and CUDA-event per-stage profiler (`slg_tome.py`),
- The minimal transformer-block integration reference (`llada_integration_example.py`),
- All experimental configurations (merge layer, token budgets, schedules, Table V component-ablation settings, and Tables VIII–IX latency/memory profiling protocol in `ablation_and_profiling_specs.py`), and
- The attention heatmap and layer-wise attention-curve analysis/plotting code (`visualize_attention_and_curves.py`).

Full runnable backbone wrappers (LaViDa, MMaDA, LLaDA-V) and `lmms-eval` benchmark evaluation scripts will be released publicly with a versioned release tag upon acceptance.

## Files & Mapping to the Manuscript

| File | Manuscript Correspondence |
|---|---|
| `slg_tome.py` | **Core SLG-ToMe Algorithm & Profiler**: `SLGToMeConfig` (merge layer $l^*=4$, weights $\alpha=1.0, \beta=0.8$, offsets $\Delta=\{\pm 1, \pm 2\}$, cosine/linear schedule Eq. 15), `compute_prompt_attention_score` (Eqs. 3–4), `minmax_normalize` (Eqs. 5 & 8), boundary-masked `compute_local_distinctiveness` (Eqs. 6–7), `slg_tome_merge` (Algorithm 1, count-normalized averaging Eq. 12, physical pruning Eqs. 13–14), and `SLGToMeProfiler` (Table VIII 5-stage CUDA-event breakdown). |
| `llada_integration_example.py` | **Transformer-Block Integration Reference**: Minimal hook showing full-length attention residual prior to merging, prompt-decider scoring, and FFN execution on the physically shortened sequence (Algorithm 1). |
| `ablation_and_profiling_specs.py` | **Reproducibility Specifications & Profiling Protocol**: Exact `SLGToMeConfig` presets for Table I (50%/33.3%/25%/16.7%/10% retention), Table II (cosine schedule $r_{\max}=0.75$), Table V (all 8 component-ablation variants), Table VI (linear vs. cosine schedules), and `profile_queries` for Tables VIII & IX (mean/P90 latency, peak GPU memory, and per-stage overhead). |
| `visualize_attention_and_curves.py` | **Attention Maps & Layer-Wise Curves**: Core analysis and plotting utilities for Fig. 1(b) (token cosine similarity), Fig. 2 (layer-wise attention heatmaps), Fig. 3 (System/Image/User $\to$ Output attention curves), and Fig. 5 (2D base-grid CAM overlays with `keep_mask` scatter-back + Mean/Max/Row-Entropy Img$\to$Img layer curves). |
| `LICENSE` | Apache License 2.0. |

## Default Hyperparameters

- Merge layer: $l^* = 4$ (0-indexed block index `3`)
- Fusion weights: $\alpha = 1.0$, $\beta = 0.8$
- Local neighborhood: $\Delta = \{-2, -1, +1, +2\}$ ($\rho = 2$, boundary shifts masked; non-visual separator tokens such as `image_newline` excluded from `visual_token_mask`)
- Deciders: prompt text tokens (`decider_type="prompt"`)
- Merging operator: count-normalized averaging (`merge_mode="average"`)
- Schedule: static $r \in \{0.50, 0.667, 0.75, 0.833, 0.90\}$ (Table I) or cosine $r_t \in [r_{\min}, r_{\max}]$ (Tables II & VI)

## License

Released under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
