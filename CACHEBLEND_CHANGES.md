# CacheBlend 修改说明

这份文档说明本次在模拟器中加入的第一阶段 `CacheBlend` 改动。

## 实现范围

这一版是“能用、结构对”的简化实现，定位是模拟器建模，不是论文算法的完整数值复现。

当前支持：

- 精确 chunk 命中
- 固定比例重算
- 可选 CPU / CXL 二级存储
- 在 trace 中体现“命中后减少计算量，但保留部分重算”
- 与现有 `prefix caching` 并行建模，但运行时互斥

当前不支持：

- layerwise blending
- 基于真实 attention 的 token 级选择性重算
- load 和 recompute 的流水重叠建模
- 多实例共享的 CacheBlend pool

## 新增命令行参数

在 [main.py](/Users/jikeyi/Desktop/大三下/ServingLLM/main.py) 中新增：

- `--enable-cacheblend`
- `--cacheblend-storage {None,CPU,CXL}`
- `--cacheblend-recompute-ratio`
- `--cacheblend-chunk-size`

## 修改的文件

### 新增文件

- [blend_cache.py](/Users/jikeyi/Desktop/大三下/ServingLLM/inference_serving/blend_cache.py)
  - 新增一个简单的精确 segment cache。
  - 使用 `LRU + lock_ref` 风格管理 chunk。
  - 负责 CacheBlend 的命中、插入、锁定、解锁、驱逐和统计。

### 修改文件

- [main.py](/Users/jikeyi/Desktop/大三下/ServingLLM/main.py)
  - 增加 CacheBlend 相关参数。
  - 将 CacheBlend 配置传入 `Scheduler` 和 `trace_generator`。
  - 增加 CacheBlend 统计输出。
  - 在模拟结束时释放 CacheBlend 缓存。
  - 第一阶段中限制 `prefix caching` 和 `cacheblend` 不能同时开启。

- [request.py](/Users/jikeyi/Desktop/大三下/ServingLLM/inference_serving/request.py)
  - 给 `Request` 增加 CacheBlend 字段：
    - `blend_segments`
    - `blend_hit_tokens`
    - `blend_recompute_tokens`
    - `blend_uncached_tokens`
    - `blend_load_tokens`
    - `blend_npu_hit_tokens`
    - `blend_storage_hit_tokens`
    - `blend_hit_segments`
    - `blend_npu_keys`
    - `blend_storage_keys`
  - 给 `Batch` 增加 `blend_recompute` 字段。

- [router.py](/Users/jikeyi/Desktop/大三下/ServingLLM/inference_serving/router.py)
  - 数据集中如果存在 `blend_segments`，会透传到 `Request`。
  - 开启 CacheBlend 时，也会使用 `input_tok_ids` / `output_tok_ids`。

- [memory_model.py](/Users/jikeyi/Desktop/大三下/ServingLLM/inference_serving/memory_model.py)
  - 增加 CacheBlend 的 NPU cache 和可选 CPU/CXL cache。
  - 增加以下能力：
    - `blend_match`
    - `lock_blend`
    - `unlock_blend`
    - `cache_unfinished_blend`
    - `cache_finished_blend`
    - `evict_blend_cache`
    - `free_cacheblend`
    - `return_cacheblend_info`
  - 区分了两类 token 数：
    - `effective compute tokens`：真正参与本轮 prefill 计算的 token
    - `resident KV tokens`：本轮需要在 NPU 上驻留的 KV token
  - 增加 CacheBlend 总体统计：
    - requested tokens
    - NPU hit tokens
    - storage hit tokens
    - recompute tokens
    - load tokens
    - hit segments

- [scheduler.py](/Users/jikeyi/Desktop/大三下/ServingLLM/inference_serving/scheduler.py)
  - 新增 `schedule_with_cacheblend()`。
  - 在调度时做：
    - chunk 命中统计
    - 有效计算 token 统计
    - storage load 统计
    - chunk cache 写入与驱逐
  - 请求完成时将 chunk 回写到 CacheBlend cache。

- [trace_generator.py](/Users/jikeyi/Desktop/大三下/ServingLLM/inference_serving/trace_generator.py)
  - 新增 `enable_cacheblend` 参数传递。
  - 将有效 prefill 长度改成：
    - 原始长度
    - 减去 hit token
    - 再加回 recompute token

- [utils.py](/Users/jikeyi/Desktop/大三下/ServingLLM/inference_serving/utils.py)
  - 在输入配置打印中增加 CacheBlend 参数展示。

## 数据输入行为

CacheBlend 支持两种输入形式：

- 数据里显式提供 `blend_segments`
- 如果没有显式提供，则根据 `input_tok_ids` 用 `--cacheblend-chunk-size` 自动切块

也就是说，这一版不要求你先重做全部数据集，只要请求里有 `input_tok_ids` 就能跑。

## 当前建模假设

这一版用了以下简化假设：

- chunk 匹配是“完全相同 token 序列”的精确匹配
- 命中 chunk 的重算 token 数 = `matched_tokens * cacheblend_recompute_ratio`
- 仅 storage 命中的 chunk 会计入 load 成本
- `CacheBlend` 与 `sub-batch interleaving` 暂不兼容
- 第一阶段不实现共享的 CacheBlend pool

## 已知限制

- 这是一个模拟器版 CacheBlend，不是 transformer 数值实现
- 没有 layerwise blending
- 没有基于稀疏 attention 的精细重算选择
- 没有 load / recompute overlap 建模
- 当前实现更适合做结构验证和性能趋势实验，不适合作为论文级精确复现
