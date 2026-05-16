# v6 12.1 TensorRT INT8 追加诊断

日期：2026-04-29

## 背景

之前的 12.1 只检查了：

```text
sess.get_providers() contains TensorrtExecutionProvider
```

这个检查太弱。它只能说明 ORT Session 注册了 TensorRT EP，不能证明全图都由 TensorRT 执行，也不能证明 INT8 QDQ 图已经被 TensorRT 融合成高质量 INT8 engine。

这次补做的目标是把 12.1 从“能跑”推进到“知道跑在哪里、有没有 QDQ/precision 红旗”。

## 新增文件

- `F:\bge_qat\diagnose_trt_int8_v6.py`
- `F:\bge_qat\eval_cache\trt_int8_v6_diagnostics\diagnostics.json`
- `F:\bge_qat\eval_cache\trt_int8_v6_diagnostics\diagnostics.md`
- `F:\bge_qat\eval_cache\trt_int8_v6_diagnostics\diagnostics.stderr.log`

## 诊断设置

使用固定 shape profile，而不是一个动态 profile 覆盖所有 workload：

| Workload | Batch | Seq len |
|---|---:|---:|
| query_b8_s32 | 8 | 32 |
| corpus_b64_s128 | 64 | 128 |

计时口径：

- 只计 `session.run`
- 不包含 tokenizer
- 不包含文本读取
- 不包含 Python batch 构造
- FP16 base 和 INT8 QDQ 使用独立 engine cache
- 开启 ORT profiling
- 开启 TensorRT subgraph dump

## 结果

| Mode | Workload | ORT profile provider time | TRT subgraphs | Mean ms | Texts/s |
|---|---|---:|---:|---:|---:|
| fp16_base | query_b8_s32 | TensorRT EP 100% / 40 events | 2 | 2.512 | 3184.2 |
| int8_qdq | query_b8_s32 | TensorRT EP 100% / 40 events | 2 | 5.113 | 1564.8 |
| fp16_base | corpus_b64_s128 | TensorRT EP 100% / 40 events | 2 | 13.321 | 4804.4 |
| int8_qdq | corpus_b64_s128 | TensorRT EP 100% / 40 events | 2 | 9.952 | 6431.0 |

速度关系：

| 对比 | INT8 / FP16 |
|---|---:|
| query_b8_s32 | 0.491x |
| corpus_b64_s128 | 1.339x |

## 关键发现

ORT profiling 显示，这两个固定 shape 的执行事件都归到 TensorRT EP 的 `TRTKernel`，所以它不是简单的 CUDA EP fallback 问题。

但 stderr 中出现了 108 条：

```text
DequantizeLinear ... [SCALE] has invalid precision Int8, ignored.
```

这说明 INT8 QDQ 图仍存在 precision/fusion 风险。更准确的判断是：

> v6 INT8 QDQ ONNX 能形成 TensorRT subgraph 并由 TensorRT EP 执行，但目前存在大量 Q/DQ scale precision 警告，尚不能证明它是高质量、充分融合、逐层 precision 正确的 INT8 engine。

## 对旧 12.1 的修正

旧 12.1 可以保留为 preliminary benchmark，但不能作为最终 TensorRT INT8 性能结论。

旧说法：

```text
两个 ONNX session 都确认使用 TensorRT EP，stderr 没有红旗。
```

现在应改为：

```text
两个 ONNX session 都成功注册 TensorRT EP。追加 ORT profiling 在两个固定 shape 上显示执行事件归 TensorRT EP，且未观察到 CUDA/CPU provider time。但 INT8 构建 stderr 出现大量 invalid precision Int8 警告，因此仍需 trtexec layer info 确认实际 layer precision 和 QDQ fusion。
```

## trtexec 状态

本机当前 PATH 和常见安装目录未找到 `trtexec.exe`。`diagnostics.md` 已经生成完整命令，待找到 TensorRT CLI 后执行：

```powershell
trtexec --onnx=F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000\onnx\model_qdq_sim.onnx --fp16 --int8 --shapes=input_ids:64x128,attention_mask:64x128,token_type_ids:64x128 --dumpLayerInfo --exportLayerInfo=F:\bge_qat\eval_cache\trt_int8_v6_diagnostics\trtexec_layerinfo\int8_qdq_corpus_b64_s128_layers.json --dumpProfile --exportProfile=F:\bge_qat\eval_cache\trt_int8_v6_diagnostics\trtexec_layerinfo\int8_qdq_corpus_b64_s128_profile.json
```

## 下一步建议

1. 找到或安装 `trtexec.exe`，跑 layer info，确认 Linear/MatMul 是否真实 INT8。
2. 检查 QDQ scale initializer 和 Cast/Transpose，定位 `invalid precision Int8` 的来源。
3. 重新导出或清理 QDQ 图，让 Q/DQ 更贴近 GEMM，减少 scale precision 警告。
4. 分开做 query engine 和 corpus engine，不再用一个动态 shape profile 混跑。
