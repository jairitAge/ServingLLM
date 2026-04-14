#!/usr/bin/env python3
"""
Run ServingLLM experiments and emit CSVs including:
1) TTFT: P95 (ms) — parsed from main.py scheduler output
2) TPOT: P95 (ms)
3) Energy efficiency (TFLOPS/W), computed from stdout + model config.

This script intentionally avoids modifying the core simulator.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple


RE_P95_TTFT = re.compile(r"P95 TTFT \(ms\):\s+([0-9.]+)")
RE_P95_TPOT = re.compile(r"P95 TPOT \(ms\):\s+([0-9.]+)")
RE_TOTAL_LAT_S = re.compile(r"Total latency \(s\):\s+([0-9.]+)")
RE_TOTAL_REQ = re.compile(r"Total requests:\s+([0-9]+)")
RE_TOTAL_PROMPT = re.compile(r"Total input tokens:\s+([0-9]+)")
RE_TOTAL_GEN = re.compile(r"Total generated tokens:\s+([0-9]+)")
RE_TOTAL_ENERGY_KJ = re.compile(r"Total energy consumption \(kJ\):\s+([0-9.]+)")


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _get_model_cfg(model_name: str) -> Dict[str, Any]:
    root = _repo_root()
    cfg_path = os.path.join(root, "model_config", f"{model_name}.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(
            f"Model config not found: {cfg_path}\n"
            f"Hint: add it under `model_config/...` so `inference_serving/utils.get_config()` can load it."
        )
    return _read_json(cfg_path)


def _prefill_flops_llama_style(*, s: int, S: int, d: int, n_head: int, kv_head: int, ffn_dim: int, vocab: int, n_layer: int, tp: int) -> int:
    # Mirrors inference_serving/prefill_ai._prefill_flops (approx).
    tp = max(1, int(tp))
    kv_dim = d * kv_head // n_head
    s = max(1, int(s))
    S = max(1, int(S))

    flops = 0
    flops += 2 * s * d * (vocab // tp)  # embedding
    for _ in range(int(n_layer)):
        flops += 8 * s * d  # norms
        flops += 2 * s * d * (d // tp)  # q
        flops += 2 * s * d * (kv_dim // tp)  # k
        flops += 2 * s * d * (kv_dim // tp)  # v
        flops += 2 * s * (d // tp) * d  # o
        flops += 4 * s * S * d  # attention core
        flops += 2 * s * d * (ffn_dim // tp)  # gate
        flops += 2 * s * d * (ffn_dim // tp)  # up
        flops += 2 * s * (ffn_dim // tp) * d  # down
        flops += 4 * s * (ffn_dim // tp)  # act
    flops += 4 * s * d  # final norm-ish
    flops += 2 * s * d * (vocab // tp)  # lm_head
    return int(flops)


def _estimate_total_flops(model_name: str, *, req_cnt: int, total_prompt: int, total_gen: int) -> int:
    cfg = _get_model_cfg(model_name)
    d = int(cfg["hidden_size"])
    n_head = int(cfg["num_attention_heads"])
    kv_head = int(cfg.get("num_key_value_heads", n_head))
    n_layer = int(cfg["num_hidden_layers"])
    vocab = int(cfg["vocab_size"])
    ffn_dim = int(cfg.get("intermediate_size", cfg.get("ffn_dim", 4 * d)))

    if req_cnt <= 0:
        return 0
    avg_prompt = max(1, int(round(total_prompt / req_cnt)))
    avg_gen = max(0, int(round(total_gen / req_cnt)))

    # Prefill: s=S=prompt length (no prefix hit in default synthetic workload)
    flops_prefill_per_req = _prefill_flops_llama_style(
        s=avg_prompt, S=avg_prompt, d=d, n_head=n_head, kv_head=kv_head, ffn_dim=ffn_dim, vocab=vocab, n_layer=n_layer, tp=1
    )

    # Decode: each token is roughly a 1-step forward with KV length growing; approximate by average KV length.
    avg_S_decode = max(1, avg_prompt + max(0, avg_gen // 2))
    flops_decode_per_tok = _prefill_flops_llama_style(
        s=1, S=avg_S_decode, d=d, n_head=n_head, kv_head=kv_head, ffn_dim=ffn_dim, vocab=vocab, n_layer=n_layer, tp=1
    )
    return int(req_cnt) * int(flops_prefill_per_req) + int(total_gen) * int(flops_decode_per_tok)


@dataclass(frozen=True)
class RunResult:
    p95_ttft_ms: Optional[float]
    p95_tpot_ms: Optional[float]
    total_latency_s: float
    total_energy_kj: Optional[float]
    req_cnt: int
    total_prompt: int
    total_gen: int

    @property
    def energy_eff_tflops_per_w(self) -> Optional[float]:
        if self.total_energy_kj is None:
            return None
        if self.total_latency_s <= 0:
            return None
        total_flops = _estimate_total_flops(
            self_model_name,  # type: ignore[name-defined]
            req_cnt=self.req_cnt,
            total_prompt=self.total_prompt,
            total_gen=self.total_gen,
        )
        avg_power_w = (self.total_energy_kj * 1000.0) / self.total_latency_s
        achieved_tflops = (total_flops / self.total_latency_s) / 1e12
        return achieved_tflops / avg_power_w if avg_power_w > 0 else None


def _parse_stdout(
    stdout: str,
) -> Tuple[Optional[float], Optional[float], float, Optional[float], int, int, int]:
    ttft_p95 = RE_P95_TTFT.findall(stdout)
    tpot_p95 = RE_P95_TPOT.findall(stdout)
    lat_m = RE_TOTAL_LAT_S.search(stdout)
    req_m = RE_TOTAL_REQ.search(stdout)
    p_m = RE_TOTAL_PROMPT.search(stdout)
    g_m = RE_TOTAL_GEN.search(stdout)
    e_m = RE_TOTAL_ENERGY_KJ.search(stdout)

    if not lat_m or not req_m or not p_m or not g_m:
        raise ValueError("Failed to parse required summary fields from main.py output.")

    # If multiple instances print percentiles, we take the max (worst-case) across instances.
    p95_ttft = max((float(x) for x in ttft_p95), default=None)
    p95_tpot = max((float(x) for x in tpot_p95), default=None)
    total_latency_s = float(lat_m.group(1))
    req_cnt = int(req_m.group(1))
    total_prompt = int(p_m.group(1))
    total_gen = int(g_m.group(1))
    energy_kj = float(e_m.group(1)) if e_m else None
    return p95_ttft, p95_tpot, total_latency_s, energy_kj, req_cnt, total_prompt, total_gen


def _run_one(
    root: str,
    *,
    cluster_cfg_path: str,
    model_name: str,
    max_batch: int,
    pd_balance: bool,
    dataset_path: Optional[str],
    num_req: int,
    main_log_level: str,
    stream_main: bool,
) -> RunResult:
    cmd = [
        sys.executable,
        os.path.join(root, "main.py"),
        "--cluster-config",
        cluster_cfg_path,
        "--max-batch",
        str(max_batch),
        "--enable-prefix-caching",
        "--log-level",
        main_log_level,
    ]
    # Prefix caching requires per-request token ids (input_tok_ids in JSONL). Without --dataset,
    # main.py uses synthetic requests with input_hash_ids=None → prefix_match skips → lock_prefix fails.
    if dataset_path:
        cmd.extend(["--dataset", dataset_path, "--num-req", str(num_req)])
    if pd_balance:
        cmd.append("--enable-pd-balance")

    if stream_main:
        # Stream merged stdout/stderr so the terminal is not idle for long runs; still capture for parsing.
        proc = subprocess.Popen(
            cmd,
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        parts: List[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            parts.append(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        proc.wait()
        out = "".join(parts)
        if proc.returncode != 0:
            raise RuntimeError(f"main.py failed (exit={proc.returncode}). Output:\n{out}")
    else:
        p = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        out = (p.stdout or "") + "\n" + (p.stderr or "")
        if p.returncode != 0:
            raise RuntimeError(f"main.py failed (exit={p.returncode}). Output:\n{out}")

    p95_ttft, p95_tpot, total_latency_s, energy_kj, req_cnt, total_prompt, total_gen = _parse_stdout(out)
    res = RunResult(
        p95_ttft_ms=p95_ttft,
        p95_tpot_ms=p95_tpot,
        total_latency_s=total_latency_s,
        total_energy_kj=energy_kj,
        req_cnt=req_cnt,
        total_prompt=total_prompt,
        total_gen=total_gen,
    )

    # Attach model name globally for efficiency computation (simple + avoids threading concerns).
    global self_model_name  # noqa: PLW0603
    self_model_name = model_name
    return res


def _build_cluster_from_template(template_path: str, model_name: str, out_path: str) -> None:
    cfg = _read_json(template_path)
    for node in cfg.get("nodes", []):
        for inst in node.get("instances", []):
            inst["model_name"] = model_name
    _write_json(out_path, cfg)


def main() -> None:
    root = _repo_root()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=os.path.join(root, "output", "experiment_tables"))
    parser.add_argument("--which", choices=["all", "ttft", "tpot", "eff"], default="all")
    parser.add_argument("--models", default="meta-llama/Llama-3.1-8B,Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--max-batches", default="8,16,32")
    parser.add_argument(
        "--dataset",
        default="dataset/sharegpt_req100_rate10_llama.jsonl",
        help="JSONL with input_tok_ids/output_tok_ids (required for prefix caching to work).",
    )
    parser.add_argument(
        "--num-req",
        type=int,
        default=100,
        help="Number of requests to load from dataset (default matches sample JSONL).",
    )
    parser.add_argument(
        "--main-log-level",
        choices=["WARNING", "INFO", "DEBUG"],
        default="WARNING",
        help="Passed to main.py --log-level (use INFO for more simulator logs).",
    )
    parser.add_argument(
        "--stream-main",
        action="store_true",
        help="Print main.py stdout/stderr live (otherwise output is buffered until each run finishes).",
    )
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    max_batches = [int(x) for x in args.max_batches.split(",") if x.strip()]

    setups = [
        #("gpu_gpu", os.path.join(root, "cluster_config", "exp_pd_gpu_gpu_power.json"), False),
        #("pnm_pnm", os.path.join(root, "cluster_config", "exp_pd_pnm_pnm_power.json"), False),
        ("gpu_pnm", os.path.join(root, "cluster_config", "exp_pd_gpu_pnm_power.json"), False),
        ("gpu_pnm_pd_balance", os.path.join(root, "cluster_config", "exp_pd_gpu_pnm_power.json"), True),
    ]

    os.makedirs(args.out_dir, exist_ok=True)

    total_runs = len(models) * len(max_batches) * len(setups)
    print(
        f"Experiment grid: {len(models)} models × {len(max_batches)} max-batches × {len(setups)} setups "
        f"= {total_runs} main.py runs.\n"
        f"Progress prints each time one run finishes; use --stream-main to see main.py output live.\n",
        flush=True,
    )
    run_idx = 0

    rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="servingllm-exp-") as td:
        for model in models:
            # quick config existence check
            _get_model_cfg(model)
            for max_b in max_batches:
                for setup_name, template, pd_balance in setups:
                    run_idx += 1
                    t0 = time.perf_counter()
                    print(
                        f"\n[{run_idx}/{total_runs}] model={model}  setup={setup_name}  "
                        f"max_batch={max_b}  pd_balance={pd_balance}  dataset={args.dataset}",
                        flush=True,
                    )
                    cfg_path = os.path.join(td, f"{setup_name}__{model.replace('/','_')}__b{max_b}.json")
                    _build_cluster_from_template(template, model, cfg_path)
                    r = _run_one(
                        root,
                        cluster_cfg_path=os.path.relpath(cfg_path, root),
                        model_name=model,
                        max_batch=max_b,
                        pd_balance=pd_balance,
                        dataset_path=args.dataset,
                        num_req=args.num_req,
                        main_log_level=args.main_log_level,
                        stream_main=args.stream_main,
                    )
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[{run_idx}/{total_runs}] done in {elapsed:.1f}s  "
                        f"P95_TTFT={r.p95_ttft_ms}ms  P95_TPOT={r.p95_tpot_ms}ms  E_kJ={r.total_energy_kj}",
                        flush=True,
                    )

                    # Compute efficiency here (needs model set)
                    global self_model_name  # noqa: PLW0603
                    self_model_name = model
                    eff = None
                    if r.total_energy_kj is not None and r.total_latency_s > 0:
                        total_flops = _estimate_total_flops(model, req_cnt=r.req_cnt, total_prompt=r.total_prompt, total_gen=r.total_gen)
                        avg_power = (r.total_energy_kj * 1000.0) / r.total_latency_s
                        achieved_tflops = (total_flops / r.total_latency_s) / 1e12
                        eff = achieved_tflops / avg_power if avg_power > 0 else None

                    rows.append(
                        {
                            "model": model,
                            "max_batch": max_b,
                            "setup": setup_name,
                            "p95_ttft_ms": r.p95_ttft_ms,
                            "p95_tpot_ms": r.p95_tpot_ms,
                            "total_latency_s": r.total_latency_s,
                            "total_energy_kj": r.total_energy_kj,
                            "energy_eff_tflops_per_w": eff,
                        }
                    )

    # Write TTFT / TPOT (P95) and energy CSVs (long-form; easiest for plotting).
    import pandas as pd  # local import so base script runs even without pandas until final write

    df = pd.DataFrame(rows).sort_values(["model", "max_batch", "setup"])
    if args.which in ("all", "ttft"):
        df[["model", "max_batch", "setup", "p95_ttft_ms"]].to_csv(os.path.join(args.out_dir, "fig1_p95_ttft.csv"), index=False)
    if args.which in ("all", "tpot"):
        df[["model", "max_batch", "setup", "p95_tpot_ms"]].to_csv(os.path.join(args.out_dir, "fig2_p95_tpot.csv"), index=False)
    if args.which in ("all", "eff"):
        df[["model", "max_batch", "setup", "energy_eff_tflops_per_w"]].to_csv(
            os.path.join(args.out_dir, "fig3_energy_efficiency.csv"), index=False
        )

    # Also dump a combined table for debugging.
    df.to_csv(os.path.join(args.out_dir, "all_metrics.csv"), index=False)

    print(f"Wrote CSVs to: {args.out_dir}")


if __name__ == "__main__":
    main()

