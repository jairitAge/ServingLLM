"""
P/D load-balance helpers: per-request prefill time (Tp) and decode memory time (Td).

Tp (prefill): roofline model max( FLOPs / peak_FP16_TFLOPS, Bytes / mem_BW_GB/s ),
              no layers.csv. FLOPs use standard LLaMA-style prefill formulas; bytes sum
              calculate_sizes(...) for the same shapes (s new tokens, S total prompt, attn kv S).

Td (decode): decode_steps * per-step bytes from calculate_sizes / decode mem BW (unchanged).
"""

from __future__ import annotations

from typing import Optional

from .memory_model import calculate_sizes
from .utils import get_config

_GBPS_TO_BPS = 1e9

# Default peak dense FP16 tensor TFLOPS (order-of-magnitude; override via cluster JSON or ctx)
_DEFAULT_PEAK_TFLOPS_FP16: dict[str, float] = {
    "H100": 1600.0,
    "A6000": 216.0,
    "A100": 312.0,
    "L40S": 180.0,
    "TPU": 200.0,
}

# Fallback when hardware string is unknown
_DEFAULT_PEAK_TFLOPS_FALLBACK = 100.0


def _fp_bytes(fp_bits: int) -> int:
    return max(1, int(fp_bits) // 8)


def _resolve_peak_tflops(hardware: str, override: Optional[float]) -> float:
    if override is not None and override > 0:
        return float(override)
    hw = hardware.upper()
    for key, val in _DEFAULT_PEAK_TFLOPS_FP16.items():
        if key in hw:
            return val
    return _DEFAULT_PEAK_TFLOPS_FALLBACK


def _resolve_mem_bw_gbps(mem_bw_gbps: Optional[float], hardware: str) -> float:
    if mem_bw_gbps is not None and mem_bw_gbps > 0:
        return float(mem_bw_gbps)
    # last-resort default if ctx missing (should not happen when main passes JSON)
    return 400.0


def _add_bytes(model: str, tp: int, fp: int, layer: str, length: int, kv_len: int | None = None) -> int:
    if layer == "rope":
        ins, w, out = calculate_sizes(model, "rope", length, True, tp=tp, fp=fp)
    elif layer == "attn":
        ins, w, out = calculate_sizes(model, "attn", length, kv_len=kv_len, tp=tp, fp=fp)
    else:
        ins, w, out = calculate_sizes(model, layer, length, tp=tp, fp=fp)
    return ins + w + out


def _prefill_flops(
    s: int,
    S: int,
    d: int,
    n_head: int,
    kv_head: int,
    ffn_dim: int,
    vocab: int,
    n_layer: int,
    tp: int,
) -> int:
    """
    LLaMA-style causal prefill: s new token positions (GEMM path), full sequence length S for KV.
    GQA: kv_dim = d * kv_head // n_head. Attention core ~ 4*s*S*d (MHA upper bound; stable for balance).
    """
    tp = max(1, int(tp))
    head_dim = d // n_head
    kv_dim = d * kv_head // n_head
    s = max(1, int(s))
    S = max(1, int(S))

    flops = 0
    # Embedding as matmul (optional compute term)
    flops += 2 * s * d * (vocab // tp)

    for _ in range(n_layer):
        # Two RMS norms ~ 8*s*d FLOPs (mul + add + reduce, coarse)
        flops += 8 * s * d
        # Q, K, V, O projections
        flops += 2 * s * d * (d // tp)
        flops += 2 * s * d * (kv_dim // tp)
        flops += 2 * s * d * (kv_dim // tp)
        flops += 2 * s * (d // tp) * d
        # Attention: QK^T + softmax@V (standard ~4*s*S*d per layer)
        flops += 4 * s * S * d
        # SwiGLU FFN
        flops += 2 * s * d * (ffn_dim // tp)
        flops += 2 * s * d * (ffn_dim // tp)
        flops += 2 * s * (ffn_dim // tp) * d
        # act_fn / SiLU elementwise on ~2*s*ffn/tp intermediates
        flops += 4 * s * (ffn_dim // tp)

    flops += 4 * s * d
    flops += 2 * s * d * (vocab // tp)
    return flops


def _prefill_bytes(model: str, tp: int, fp: int, s: int, S: int, n_layer: int) -> int:
    """Sum input+weight+output bytes for one prefill forward (matches trace layer stack, non-MoE)."""
    s = max(1, int(s))
    S = max(1, int(S))
    b = 0
    b += _add_bytes(model, tp, fp, "embedding", s)

    for _ in range(n_layer):
        b += _add_bytes(model, tp, fp, "input_layernorm", s)
        b += _add_bytes(model, tp, fp, "q_proj", s)
        b += _add_bytes(model, tp, fp, "k_proj", s)
        b += _add_bytes(model, tp, fp, "v_proj", s)
        b += _add_bytes(model, tp, fp, "rope", s)
        b += _add_bytes(model, tp, fp, "attn", s, kv_len=S)
        b += _add_bytes(model, tp, fp, "o_proj", s)
        b += _add_bytes(model, tp, fp, "post_layernorm", s)
        b += _add_bytes(model, tp, fp, "gate_proj", s)
        b += _add_bytes(model, tp, fp, "up_proj", s)
        b += _add_bytes(model, tp, fp, "act_fn", s)
        b += _add_bytes(model, tp, fp, "down_proj", s)

    b += _add_bytes(model, tp, fp, "final_layernorm", s)
    b += _add_bytes(model, tp, fp, "lm_head", s)
    return b


def estimate_prefill_ns(
    model: str,
    hardware: str,
    tp: int,
    fp_bits: int,
    input_tokens: int,
    prefix_hit_tokens: int,
    *,
    peak_tflops_fp16: Optional[float] = None,
    mem_bw_gbps: Optional[float] = None,
) -> Optional[int]:
    """
    One prefill forward: roofline time = max( FLOPs / peak_TFLOPS, Bytes / mem_BW_GB/s ) in ns.

    s = max(1, input_tokens - prefix_hit_tokens) (new tokens); S = input_tokens (full prompt for KV).
    peak_tflops_fp16: optional override (cluster instance key peak_tflops_fp16); else table by hardware name.
    mem_bw_gbps: HBM/DRAM BW from npu_mem.mem_bw in cluster JSON.
    """
    config = get_config(model)
    if config.get("num_local_experts"):
        return None

    fp = _fp_bytes(fp_bits)
    tp_w = max(1, int(tp))
    S = max(1, int(input_tokens))
    hit = max(0, int(prefix_hit_tokens))
    s = max(1, S - hit)

    d = int(config["hidden_size"])
    n_head = int(config["num_attention_heads"])
    kv_head = int(config.get("num_key_value_heads", n_head))
    ffn_dim = int(config.get("intermediate_size", config.get("ffn_dim", 4 * d)))
    vocab = int(config["vocab_size"])
    n_layer = int(config["num_hidden_layers"])

    flops = _prefill_flops(s, S, d, n_head, kv_head, ffn_dim, vocab, n_layer, tp_w)
    bytes_total = _prefill_bytes(model, tp_w, fp, s, S, n_layer)

    peak = _resolve_peak_tflops(hardware, peak_tflops_fp16)
    bw = _resolve_mem_bw_gbps(mem_bw_gbps, hardware)

    # t_compute_ns = flops / (peak * 1e12 FLOP/s) * 1e9 = flops / peak / 1000
    t_compute_ns = int(flops / peak / 1000.0) if peak > 0 else 0
    # t_mem_ns = bytes / (bw GB/s); GB/s treated as 1e9 B/s → seconds = bytes/(bw*1e9), ns = bytes/bw
    t_mem_ns = int(bytes_total / bw) if bw > 0 else 0

    return max(1, max(t_compute_ns, t_mem_ns))


def _decode_step_memory_bytes(model: str, tp: int, fp: int, kv_len: int) -> int:
    """DRAM traffic proxy for one decode step (one new token): activations + weights + KV in attn."""
    b = 0
    for ln in ("input_layernorm", "q_proj", "k_proj", "v_proj"):
        ins, w, out = calculate_sizes(model, ln, 1, tp=tp, fp=fp)
        b += ins + w + out
    ins, w, out = calculate_sizes(model, "rope", 1, True, tp=tp, fp=fp)
    b += ins + w + out
    ins, w, out = calculate_sizes(model, "attn", 1, kv_len=kv_len, tp=tp, fp=fp)
    b += ins + w + out
    for ln in ("o_proj", "post_layernorm", "gate_proj", "up_proj", "act_fn", "down_proj"):
        ins, w, out = calculate_sizes(model, ln, 1, tp=tp, fp=fp)
        b += ins + w + out
    return b


def estimate_decode_total_ns(
    model: str,
    decode_tp: int,
    fp_bits: int,
    prompt_tokens: int,
    decode_tokens: int,
    mem_bw_gbps: float,
) -> int:
    """
    Memory-bound decode phase: sum over steps of (weights+activations+KV) / mem bandwidth.

    Uses an average KV length per step prompt_tokens + decode_tokens//2 for the attn term.
    """
    if decode_tokens <= 0 or mem_bw_gbps <= 0:
        return 0
    fp = _fp_bytes(fp_bits)
    tp = max(1, int(decode_tp))
    cfg = get_config(model)
    n_layer = int(cfg["num_hidden_layers"])

    ctx_mid = max(0, int(prompt_tokens) + max(0, int(decode_tokens) // 2))
    kv_len = max(0, ctx_mid - 1)
    per_layer = _decode_step_memory_bytes(model, tp, fp, kv_len)
    per_step = per_layer * n_layer
    ins, w, out = calculate_sizes(model, "lm_head", 1, tp=tp, fp=fp)
    per_step += ins + w + out

    total_bytes = per_step * int(decode_tokens)
    bw_bps = float(mem_bw_gbps) * _GBPS_TO_BPS
    return int(total_bytes / bw_bps * 1e9)


def partition_pd_by_intensity(
    estimates: list[dict],
) -> set[int]:
    """
    Greedy balance: minimize gap between T_P and T_D.

    Initially all requests prefill on P: T_P = sum(tp_on_p), T_D = sum(td).
    While T_D < T_P, move the remaining request with smallest I=tp_on_p/td from P to D
    (prefill on decode HW), updating T_P -= tp_on_p, T_D += tp_on_decode.

    Each estimate dict must have keys: idx, tp_p, tp_d, td (all ints/floats, td>0 for I).

    Returns set of idx assigned to decode-side prefill.
    """
    if not estimates:
        return set()

    tp_p_sum = sum(int(e["tp_p"]) for e in estimates)
    td_sum = sum(int(e["td"]) for e in estimates)
    t_p = tp_p_sum
    t_d = float(td_sum)

    ranked = sorted(
        estimates,
        key=lambda e: (int(e["tp_p"]) / max(int(e["td"]), 1), e["idx"]),
    )
    on_decode: set[int] = set()

    for e in ranked:
        if t_d >= t_p:
            break
        tp_p = int(e["tp_p"])
        tp_d = int(e["tp_d"])
        t_p -= tp_p
        t_d += tp_d
        on_decode.add(int(e["idx"]))

    return on_decode
