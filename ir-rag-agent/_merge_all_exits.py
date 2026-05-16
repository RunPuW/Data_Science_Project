"""Merge L12 + L10_RAW (from backup) with L12_INT8 (from new run) into main artifact."""
import json

ARTIFACT = 'experiments/paper_artifacts/2026-05-05_nq_open_base_bge_n200_k5_gpt-4o-mini.json'
BACKUP = 'experiments/paper_artifacts/2026-05-05_nq_open_base_bge_n200_k5_gpt-4o-mini_L12L10RAW_backup.json'

with open(ARTIFACT, encoding='utf-8') as f:
    current = json.load(f)
with open(BACKUP, encoding='utf-8') as f:
    backup = json.load(f)

print(f"Current keys: {list(current['results'].keys())}")
print(f"Backup keys: {list(backup['results'].keys())}")

# Add missing exits from backup
for exit_mode in ['L12', 'L10_RAW']:
    if exit_mode not in current['results'] and exit_mode in backup['results']:
        current['results'][exit_mode] = backup['results'][exit_mode]
        print(f"Added {exit_mode} from backup")
    elif exit_mode in current['results']:
        print(f"{exit_mode} already in current")

with open(ARTIFACT, 'w', encoding='utf-8') as f:
    json.dump(current, f, indent=2, ensure_ascii=False)

print(f"\nMerged artifact: {list(current['results'].keys())}")
for k, v in current['results'].items():
    a = v['agg']
    print(f"  {k}: EM={a['em_mean']:.4f}, F1={a['f1_mean']:.4f}, hit@5={a['retrieval_hit_k']:.4f}, n={a.get('n_warm', '?')}")
