# v6 768d vs 256d Retrieval Quality

## Runtime Estimate

- Estimated total runnable time: `11.4 min`
- Time budget: `240.0 min`

## Metrics

| Method | Dim | Search seconds | QPS | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact_gpu | 768 | 2.61 | 2834.6 | 0.70860 | 0.73953 | 0.86084 | 0.84873 |
| exact_gpu | 256 | 1.34 | 5546.2 | 0.63753 | 0.67092 | 0.80385 | 0.78469 |
| hnsw_existing_index | 768 | 7.22 | 1026.2 | 0.59021 | 0.61604 | 0.71263 | 0.72755 |
| hnsw_existing_index | 256 | 2.93 | 2528.7 | 0.52140 | 0.54764 | 0.64801 | 0.65742 |
