# v6 Follow-up Resume Status

更新时间：2026-04-29 01:20 左右

## 当前状态

本次尝试启动了 `run_v6_followup_experiments.ps1 -TimeBudgetMinutes 60`，但只进入了第一个实验：

```text
12.1 fixed TensorRT encoding benchmark
```

该实验在 3600 秒超时后被 runner 按预算规则停止。第二个实验：

```text
12.2 768d vs 256d retrieval quality
```

尚未正式启动。

## 已保存的中间结果

### TensorRT encoding benchmark

日志：

```text
F:\bge_qat\eval_cache\v6_followup_logs\encoding_benchmark.stdout.log
F:\bge_qat\eval_cache\v6_followup_logs\encoding_benchmark.stderr.log
```

其中 stdout 为空，stderr 约 10MB，主要是 TensorRT/ORT build log。

本次没有生成最终 benchmark 结果：

```text
F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed.json
F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed.md
```

原因：进程在 TensorRT engine 构建/解析阶段被超时停止，尚未进入完整 benchmark 和结果写出阶段。

### TensorRT cache

已经保存了新的 `base_fp16` TensorRT engine/timing cache：

```text
F:\bge_qat\eval_cache\trt_engines_v6\base_fp16\
```

其中包括新的 FP16 engine 和 timing cache。明天继续跑 `12.1` 时，理论上可以复用这部分 cache，不需要完全从零构建 FP16 engine。

注意：目前还没有看到 `v6_int8` cache 完成，因此 INT8 engine 可能仍需要构建。

### Retrieval quality estimate

已有 estimate-only 报告：

```text
F:\bge_qat\eval_cache\v6_256d_quality_report.json
F:\bge_qat\eval_cache\v6_256d_quality_report.md
```

这不是正式质量结果，只是运行时间估计。

估计结果：

```text
12.2 retrieval quality: about 6.0 minutes
```

## 明天推荐执行顺序

建议先跑 `12.2`，因为它不依赖 TensorRT engine 构建，预计约 6 分钟，可以快速得到 256d 质量结论：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File 'F:\bge_qat\run_v6_followup_experiments.ps1' -SkipEncoding -TimeBudgetMinutes 60
```

输出：

```text
F:\bge_qat\eval_cache\v6_256d_quality_report.json
F:\bge_qat\eval_cache\v6_256d_quality_report.md
F:\bge_qat\eval_cache\v6_followup_logs\retrieval_quality.stdout.log
F:\bge_qat\eval_cache\v6_followup_logs\retrieval_quality.stderr.log
```

然后单独跑 `12.1`：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File 'F:\bge_qat\run_v6_followup_experiments.ps1' -SkipQuality -TimeBudgetMinutes 60
```

输出：

```text
F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed.json
F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed.md
F:\bge_qat\eval_cache\v6_followup_logs\encoding_benchmark.stdout.log
F:\bge_qat\eval_cache\v6_followup_logs\encoding_benchmark.stderr.log
```

## 重要说明

- 可以从现有 TensorRT cache 继续，不是完全从零开始。
- 但 `benchmark_int8_encoding_v6.py` 本身没有 batch-level checkpoint；如果中途停止，最终 JSON/MD 不会部分写出。
- `12.2` 尚未跑过，可以明天直接单独跑。
- 如果 `12.1` 明天仍然在 1 小时内跑不完，需要进一步优化 TensorRT 构建流程，例如关闭 verbose build log、固定更窄的 profile、或直接复用 `v6_trt_peak_cache` 的 engine 设计。
