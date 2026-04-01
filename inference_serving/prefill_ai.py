"""
Prefill arithmetic intensity (FLOPs / NPU byte traffic) for routing decisions.
"""

from __future__ import annotations

from .memory_model import calculate_sizes
from .utils import get_config


def prefill_arithmetic_intensity(
    model: str,
    s_new: int,
    hit_tokens: int,
    npus_per_group: int,
    fp_bits: int,
) -> float:
    """
    Arithmetic intensity for *new* prefill tokens (s_new) with KV prefix hit_tokens.
    MoE models return inf (bypass disabled).
    """
    config = get_config(model)
    if config.get("num_local_experts"):
        return float("inf")

    # Keep the layer list aligned with trace generation / perf DB naming.
    # These names are the same "layer_name" keys used in llm_profile perf tables.
    _BLOCK_LAYER_SEQUENCE = (
        "input_layernorm",
        "q_proj",
        "k_proj",
        "v_proj",
        "rope",
        "attn",  # uses kv_len
        "o_proj",
        "post_layernorm",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    s_new = max(int(s_new), 1)
    hit_tokens = max(int(hit_tokens), 0)
    fp = max(fp_bits // 8, 1)
    tp = max(int(npus_per_group), 1)

    n_embd = config["hidden_size"]
    n_head = config["num_attention_heads"]
    kv_head = config.get("num_key_value_heads", n_head)
    group = max(n_head // kv_head, 1)
    kv_dim = n_embd // group
    ffn_dim = config.get("intermediate_size", config.get("ffn_dim"))
    if ffn_dim is None:
        raise ValueError("No FFN dim in model config")
    n_layer = config["num_hidden_layers"]
    vocab = config["vocab_size"]
    ctx = hit_tokens + s_new

    total_bytes = 0

    def acc_bytes(layer_name, length, kv_len=None):
        nonlocal total_bytes
        if kv_len is not None:
            a, b, c = calculate_sizes(
                model, layer_name, length, kv_len=kv_len, tp=tp, fp=fp
            )
        else:
            a, b, c = calculate_sizes(model, layer_name, length, tp=tp, fp=fp)
        total_bytes += a + b + c

    acc_bytes("embedding", s_new)
    for _ in range(n_layer):
        for layer_name in _BLOCK_LAYER_SEQUENCE:
            if layer_name == "attn":
                acc_bytes(layer_name, s_new, hit_tokens)
            else:
                acc_bytes(layer_name, s_new)
    acc_bytes("final_layernorm", s_new)
    acc_bytes("lm_head", s_new)

    if total_bytes <= 0:
        return float("inf")

    flops = 0.0
    flops += 2.0 * s_new * min(vocab, (vocab // tp) * tp) * n_embd

    for _ in range(n_layer):
        flops += 2.0 * s_new * n_embd * n_embd
        flops += 2.0 * s_new * n_embd * kv_dim
        flops += 2.0 * s_new * n_embd * kv_dim
        flops += 2.0 * s_new * ctx * n_embd
        flops += 2.0 * s_new * ctx * n_embd
        flops += 2.0 * s_new * n_embd * n_embd
        flops += 2.0 * s_new * n_embd * ffn_dim
        flops += 2.0 * s_new * n_embd * ffn_dim
        flops += 2.0 * s_new * ffn_dim * n_embd

    flops += 2.0 * s_new * n_embd
    flops += 2.0 * s_new * n_embd * (vocab // tp) * tp

    return flops / total_bytes
