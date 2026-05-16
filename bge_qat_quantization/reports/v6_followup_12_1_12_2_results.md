# v6 补跑实验 12.1 / 12.2 结果摘要

日期：2026-04-29

## 结论状态

12.1 现在降级为 deployment smoke test + preliminary benchmark。它能证明 v6 ONNX 可以通过 ORT TensorRT EP 运行，但不能单独证明 INT8 图已经高覆盖率、高融合度地使用 TensorRT INT8 kernel。

12.2 仍然是有效的检索系统实验。它证明 256d 截断有明确速度和空间收益，但质量下降偏大，后续 v7 应该引入 Matryoshka loss。

## 12.1 TensorRT Encoding Benchmark

输出文件：

- `F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed.json`
- `F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed.md`

旧 benchmark 的 provider 检查：

| 模式 | TensorRT EP registered |
|---|---:|
| onnx_trt_fp16_base | YES |
| onnx_trt_int8_v6 | YES |

这个检查只说明 ORT Session 注册了 TensorRT EP，不等价于证明全图都由 TensorRT 执行，也不等价于证明 INT8 MatMul/GEMM 主要跑在 INT8 Tensor Core 上。ORT TensorRT EP 会把可支持子图交给 TensorRT，不支持部分可以交给 CUDA EP。

旧 benchmark 的吞吐结果：

| Workload | Batch | TRT FP16 Texts/s | v6 INT8 Texts/s | INT8 / TRT FP16 |
|---|---:|---:|---:|---:|
| queries | 1 | 259.0 | 226.2 | 0.873x |
| queries | 8 | 1181.0 | 1032.9 | 0.875x |
| corpus | 32 | 1954.9 | 1710.6 | 0.875x |
| corpus | 64 | 2039.9 | 1992.1 | 0.977x |

和 PyTorch BF16 base 比，v6 INT8 TensorRT 更快：

| Workload | Batch | v6 INT8 / PyTorch BF16 |
|---|---:|
| queries | 1 | 4.08x |
| queries | 8 | 2.66x |
| corpus | 32 | 1.75x |
| corpus | 64 | 1.52x |

注意：上表不能解释为 INT8 量化收益，因为这里混入了 TensorRT 引擎相对 PyTorch eager/Transformers 的框架加速。真正的量化净收益必须看 `v6 INT8 / TRT FP16`。

## 12.1 追加诊断

追加诊断文件：

- `F:\bge_qat\diagnose_trt_int8_v6.py`
- `F:\bge_qat\eval_cache\trt_int8_v6_diagnostics\diagnostics.json`
- `F:\bge_qat\eval_cache\trt_int8_v6_diagnostics\diagnostics.md`
- `F:\bge_qat\eval_cache\trt_int8_v6_diagnostics\diagnostics.stderr.log`

诊断方法：

- 使用固定 shape profile：`query_b8_s32` 和 `corpus_b64_s128`
- 只计时纯 `session.run`，不包含 tokenizer、文本读取和 Python batch 构造
- 开启 ORT profiling
- 开启 `trt_dump_subgraphs`
- FP16 base 和 INT8 QDQ 分开使用独立 engine cache

诊断结果：

| Mode | Workload | ORT profile provider time | TRT subgraphs | Mean ms | Texts/s |
|---|---|---:|---:|---:|---:|
| fp16_base | query_b8_s32 | TensorRT EP 100% / 40 events | 2 | 2.512 | 3184.2 |
| int8_qdq | query_b8_s32 | TensorRT EP 100% / 40 events | 2 | 5.113 | 1564.8 |
| fp16_base | corpus_b64_s128 | TensorRT EP 100% / 40 events | 2 | 13.321 | 4804.4 |
| int8_qdq | corpus_b64_s128 | TensorRT EP 100% / 40 events | 2 | 9.952 | 6431.0 |

这说明固定 shape 下，ORT profile 看到的执行事件确实落在 TensorRT EP 的 `TRTKernel` 上，并且不是大量 CUDA EP fallback。

但 stderr 里同时出现了 108 条：

```text
DequantizeLinear ... [SCALE] has invalid precision Int8, ignored.
```

这说明 INT8 QDQ 图仍存在 TensorRT precision/fusion 风险。也就是说，当前证据更准确地支持这个结论：

> v6 INT8 QDQ ONNX 能被 TensorRT EP 接住并形成 TRT subgraph，但仍有大量 Q/DQ scale precision 警告，尚不能证明它是一个高质量、充分融合、layer precision 正确的 INT8 engine。

固定 shape 结果也说明旧动态 benchmark 的结论不能一刀切：

| 对比 | 固定 shape 结果 |
|---|---:|
| query_b8_s32 INT8 / FP16 | 0.491x |
| corpus_b64_s128 INT8 / FP16 | 1.339x |

短 query 上 INT8 更慢，长 corpus 上 INT8 更快。这说明 dynamic profile、shape、QDQ overhead、kernel launch 和 sequence length 都会显著影响结果，不能只用一个混合 profile benchmark 给出最终判断。

## 12.1 当前判断

1. 旧 12.1 不是废实验，但只能作为 TRT 部署 smoke 和初步吞吐观察。
2. 旧结论“stderr 没有红旗”需要撤回，因为追加诊断发现 INT8 构建有大量 `invalid precision Int8` 警告。
3. ORT profiling 显示代表固定 shape 的执行事件 100% 归 TensorRT EP，但这仍不是 layer precision 证明。
4. 还缺最终证据：`trtexec --dumpLayerInfo --exportLayerInfo` 的逐层 precision 检查。
5. 本机当前 PATH 和常见安装目录未找到 `trtexec.exe`，所以 layer precision 检查命令已生成在 `diagnostics.md`，但尚未执行。

## 12.2 768d vs 256d 检索质量和速度

输出文件：

- `F:\bge_qat\eval_cache\v6_256d_quality_report.json`
- `F:\bge_qat\eval_cache\v6_256d_quality_report.md`

这次 exact 768d 和 exact 256d 都用同一个脚本现跑，不再混用旧 runtime。

| Method | Dim | Search seconds | QPS | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact_gpu | 768 | 2.61 | 2834.6 | 0.70860 | 0.73953 | 0.86084 | 0.84873 |
| exact_gpu | 256 | 1.34 | 5546.2 | 0.63753 | 0.67092 | 0.80385 | 0.78469 |
| hnsw_existing_index | 768 | 7.22 | 1026.2 | 0.59021 | 0.61604 | 0.71263 | 0.72755 |
| hnsw_existing_index | 256 | 2.93 | 2528.7 | 0.52140 | 0.54764 | 0.64801 | 0.65742 |

速度收益：

| 对比 | 加速 |
|---|---:|
| exact 256d vs exact 768d | 1.96x |
| HNSW 256d vs HNSW 768d | 2.46x |

索引空间：

| Index | Size |
|---|---:|
| 768d HNSW | 8.82 GB |
| 256d HNSW | 3.46 GB |

256d HNSW 占 768d HNSW 的 39.2%，等价于索引约缩小 2.55x。

质量变化：

| 对比 | NDCG@10 drop | NDCG@100 drop | Recall@100 drop | MRR drop |
|---|---:|---:|---:|---:|
| exact 256d vs 768d | -0.07108 (-10.0%) | -0.06862 (-9.3%) | -0.05699 (-6.6%) | -0.06404 (-7.5%) |
| HNSW 256d vs 768d | -0.06881 (-11.7%) | -0.06840 (-11.1%) | -0.06462 (-9.1%) | -0.07013 (-9.6%) |

通俗解释：256d 截断确实让检索更快、索引更小，像是把每条向量的身份证从 768 个数字缩成 256 个数字，比较时自然少算很多。但当前只是直接截断，没有经过 Matryoshka 训练让前 256 维专门承载语义，所以质量掉了约 9% 到 12%。这证明 v7 的 MRL 不是锦上添花，而是让 256d 真正可用的关键训练目标。

## 下一步

1. 找到或安装 `trtexec.exe`，跑 `diagnostics.md` 里的 layer info 命令，确认每层 precision。
2. 针对 `invalid precision Int8`，检查 QDQ scale initializer 类型、Q/DQ 是否贴近 GEMM、是否有 Cast/Transpose 打断融合。
3. 分离 query/corpus engine profile，而不是一个动态 profile 覆盖所有 batch/seq。
4. 保留 12.2 作为检索系统收益证据，v7 重点转向 Matryoshka 训练。
