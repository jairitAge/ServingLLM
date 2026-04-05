# CacheBlend 行为说明（当前实现）

本文档描述**当前**模拟器里 CacheBlend 的建模方式。旧版基于 `BlendCache` 的 chunk 命中与自动切块逻辑已**不再使用**；以下为准。

## 设计目标

在**不实现**真实 layerwise blending、不维护 chunk 级 KV 存储的前提下，用**会话轮次标记** + **固定重算比例**，在调度与 trace 里近似「多轮对话里后续轮大量复用、但仍需按比例重算」的算力与 GEMM 长度。

## 核心建模（必读）

1. **与 prefix caching 的关系**  
   CacheBlend **可以与** `--enable-prefix-caching` **同时开启**。同时开启时，走带 prefix 的调度路径，在 prefix 锁定/命中长度确定之后，再对 prefill 做 CacheBlend 的 `blend_match`。

2. **不再做 chunk 命中判断**  
   不再根据 `blend_segments` 或 `input_tok_ids` 自动切块，也不再调用 `BlendCache` 做精确 segment 匹配。`inference_serving/blend_cache.py` 若仍存在，仅作历史遗留，主流程不依赖。

3. **何时视为「CacheBlend 全命中」**  
   由请求字段 **`turn_in_session`** 决定（从 JSONL 读入，缺省为 `0`）：
   - **`turn_in_session == 0`**：首轮（新会话第一条用户消息），**不走** CacheBlend 的「全命中 + 比例重算」分支（`blend_match` 会把本轮当作未命中 blend 的语义处理）。
   - **`turn_in_session >= 1`**：会话内**后续轮**。模拟器**假定**在 prefix 命中长度之后的增量部分为 **100% cache hit**（命中量体现在 `blend_hit_tokens` 等统计上），**真正参与 prefill GEMM 的有效长度**按下面公式缩小。

4. **重算比例（可调）**  
   参数：`--cacheblend-recompute-ratio`（默认 **0.15**）。  
   令 `ph = prefix_cache_hit`（未开 prefix 时为 0），`after_prefix = max(1, input - ph)`。当 `turn_in_session >= 1` 且 `after_prefix > 0` 时：
   - 命中 token 数（建模上）：`after_prefix`（全部算命中）。
   - **重算 token 数**：`min(after_prefix, max(1, round(after_prefix * ratio)))`，即按比例重算，且至少 1 token。
   - **有效 prefill GEMM token 数**（用于调度上限与 trace）：与上述重算规模一致（见 `get_prefill_budget_tokens`），并汇总到 batch 的 **`effective_gemm_len`**。

5. **trace**  
   若 batch 上设置了 `effective_gemm_len`，`trace_generator` 会用它作为 prefill 的 `total_len`（含普通与部分 interleaved 分支），以反映「命中后仍只做比例重算」的有效计算量。

## 数据集约定

- 建议在 JSONL 中为每条请求提供 **`turn_in_session`**（0/1/2…）。多轮场景下，**新加的后续轮**应标成 `>= 1`，表示「相对首轮上下文，后续增量按 100% hit + 比例重算」。
- 可选 **`session_id`**：用于 `dataset/shuffle_jsonl_preserve_multiturn_order.py` 在**全局打乱请求顺序**时，保持**同一会话内**按 `turn_in_session` 递增顺序不被打乱。

## 命令行参数（main.py）

| 参数 | 含义 |
|------|------|
| `--enable-cacheblend` | 开启 CacheBlend 建模 |
| `--cacheblend-recompute-ratio` | 后续轮在 `after_prefix` 上的重算比例，默认 `0.15` |
| `--cacheblend-storage` | 历史/统计用；当前简化路径下无独立 CacheBlend 二级存储逻辑时可忽略实质影响 |
| `--cacheblend-chunk-size` | **已不再参与**新版 CacheBlend 命中逻辑，保留仅为 CLI 兼容，可忽略 |

## 主要涉及文件

| 文件 | 作用 |
|------|------|
| `inference_serving/request.py` | `Request.turn_in_session`；`Batch.effective_gemm_len` |
| `inference_serving/router.py` | 从数据集读取 `turn_in_session` |
| `inference_serving/memory_model.py` | `blend_match`、`get_prefill_budget_tokens`、统计汇总；无 BlendCache 依赖 |
| `inference_serving/scheduler.py` | prefix+cacheblend 同开时走 `schedule_with_prefix` 并调用 `blend_match`；仅 cacheblend 时走简化路径；写入 `effective_gemm_len` |
| `inference_serving/trace_generator.py` | 使用 `effective_gemm_len` 作为 prefill 长度 |
| `main.py` | 传入开关与比例；**仍禁止** CacheBlend 与 `--enable-sub-batch-interleaving` 同时开启 |

## 明确不支持 / 未建模

- 真实 attention 下的 token 级选择性重算、layerwise blending  
- load 与 recompute 流水重叠  
- CacheBlend 与 **sub-batch interleaving** 同时启用（运行时会报错）

## 小结

**一句话**：`turn_in_session >= 1` 的请求在 prefix 之后的增量上被当作 **100% hit**，prefill 有效 GEMM 长度仅为该增量的 **`cacheblend_recompute_ratio` 比例**；可与 prefix caching 并行打开，**不再**自行切 chunk 或判断 chunk 是否命中。
