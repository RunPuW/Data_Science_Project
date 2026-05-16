import json, shutil
src = 'experiments/paper_artifacts/2026-05-05_nq_open_base_bge_n200_k5_gpt-4o-mini.json'
dst = 'experiments/paper_artifacts/2026-05-05_nq_open_base_bge_n200_k5_gpt-4o-mini_L10_RAW_backup.json'
shutil.copy2(src, dst)
d = json.load(open(src, encoding='utf-8'))
r = d['results']['L10_RAW']['agg']
print(f"Saved L10_RAW backup to {dst}")
print(f"EM={r['em_mean']:.4f}, F1={r['f1_mean']:.4f}, hit@5={r['retrieval_hit_k']:.4f}")
print(f"n_warm={r.get('n_warm', 'unknown')}")
