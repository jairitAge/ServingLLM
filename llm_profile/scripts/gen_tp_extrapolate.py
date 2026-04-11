#!/usr/bin/env python3
"""Extrapolate perf CSVs from tp1+tp2 to tpK using L(tp)=L1/tp + B*log2(tp), B=L2-L1/2."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

TIME_COLS = [
    "time_stats.attn_prefill.min",
    "time_stats.attn_prefill.max",
    "time_stats.attn_prefill.mean",
    "time_stats.attn_prefill.median",
    "time_stats.attn_prefill.std",
    "time_stats.attn_decode.min",
    "time_stats.attn_decode.max",
    "time_stats.attn_decode.mean",
    "time_stats.attn_decode.median",
    "time_stats.attn_decode.std",
]
SKIP_FOR_KEY = set(TIME_COLS) | {"num_tensor_parallel_workers"}


def attention_key(row: dict, header: list[str]) -> tuple:
    return tuple((h, row[h]) for h in header if h not in SKIP_FOR_KEY)


def gen_tp(base: Path, tp_target: int) -> Path:
    log2_tp = math.log2(tp_target)

    def extrap(t1: float, t2: float, as_int: bool) -> float | int:
        b = t2 - t1 / 2.0
        v = t1 / tp_target + b * log2_tp
        if v < 0:
            v = 0.0
        if as_int:
            return max(1, int(round(v)))
        return v

    out_dir = base / f"tp{tp_target}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions").mkdir(exist_ok=True)

    with open(base / "tp1" / "layers.csv", newline="") as f1, open(
        base / "tp2" / "layers.csv", newline=""
    ) as f2, open(out_dir / "layers.csv", "w", newline="") as fo:
        r1, r2 = csv.reader(f1), csv.reader(f2)
        w = csv.writer(fo)
        h1 = next(r1)
        assert next(r2) == h1
        w.writerow(h1)
        i_lat = h1.index("latency(ns)")
        i_tp = h1.index("tp_size")
        for row1, row2 in zip(r1, r2):
            out = row1[:]
            out[i_tp] = str(tp_target)
            out[i_lat] = str(extrap(float(row1[i_lat]), float(row2[i_lat]), True))
            w.writerow(out)

    for name in ("attn_decode_predictions.csv", "attn_prefill_predictions.csv"):
        with open(base / "tp1" / "predictions" / name, newline="") as f1, open(
            base / "tp2" / "predictions" / name, newline=""
        ) as f2, open(out_dir / "predictions" / name, "w", newline="") as fo:
            r1, r2 = csv.reader(f1), csv.reader(f2)
            w = csv.writer(fo)
            h = next(r1)
            assert next(r2) == h
            w.writerow(h)
            ip = h.index("prediction")
            for row1, row2 in zip(r1, r2):
                o = row1[:]
                o[ip] = str(extrap(float(row1[ip]), float(row2[ip]), True))
                w.writerow(o)

    with open(base / "tp1" / "attention.csv", newline="") as f1, open(
        base / "tp2" / "attention.csv", newline=""
    ) as f2:
        r1 = csv.DictReader(f1)
        r2 = csv.DictReader(f2)
        header = r1.fieldnames
        assert r2.fieldnames == header
        d1 = {attention_key(row, header): row for row in r1}
        d2 = {attention_key(row, header): row for row in r2}

    b_samples = {c: [] for c in TIME_COLS}
    for k in d1.keys() & d2.keys():
        a, b = d1[k], d2[k]
        for c in TIME_COLS:
            v1, v2 = a[c].strip(), b[c].strip()
            if not v1 or not v2:
                continue
            t1, t2 = float(v1), float(v2)
            b_samples[c].append(t2 - t1 / 2.0)

    b_median = {}
    for c in TIME_COLS:
        xs = b_samples[c]
        if not xs:
            b_median[c] = 0.0
        else:
            xs.sort()
            b_median[c] = xs[len(xs) // 2]

    def row_from_pair(row1: dict, row2: dict) -> dict:
        out = dict(row1)
        out["num_tensor_parallel_workers"] = str(tp_target)
        for c in TIME_COLS:
            v1, v2 = row1[c].strip(), row2[c].strip()
            if not v1 or not v2:
                out[c] = row1[c]
                continue
            out[c] = str(extrap(float(v1), float(v2), False))
        return out

    def row_tp2_only(row2: dict) -> dict:
        out = dict(row2)
        out["num_tensor_parallel_workers"] = str(tp_target)
        for c in TIME_COLS:
            v2 = row2[c].strip()
            if not v2:
                out[c] = row2[c]
                continue
            t2 = float(v2)
            b0 = b_median[c]
            t1_est = max(1e-18, 2.0 * (t2 - b0))
            out[c] = str(extrap(t1_est, t2, False))
        return out

    with open(base / "tp2" / "attention.csv", newline="") as f2:
        r2 = csv.DictReader(f2)
        header = r2.fieldnames
        rows_out = []
        for row in r2:
            k = attention_key(row, header)
            if k in d1:
                rows_out.append(row_from_pair(d1[k], row))
            else:
                rows_out.append(row_tp2_only(row))

    with open(out_dir / "attention.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=header, lineterminator="\n")
        w.writeheader()
        w.writerows(rows_out)

    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hardware-root", type=Path, default=Path("perf_models/A6000"))
    ap.add_argument("--tp", type=int, required=True, help="target tensor parallel degree")
    args = ap.parse_args()
    root = args.hardware_root.resolve()
    if not root.is_dir():
        raise SystemExit(f"not a directory: {root}")
    for model_dir in sorted(root.glob("*/*")):
        if not model_dir.is_dir():
            continue
        if (model_dir / "tp1").is_dir() and (model_dir / "tp2").is_dir():
            d = gen_tp(model_dir, args.tp)
            print(d)


if __name__ == "__main__":
    main()
