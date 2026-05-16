"""Merge L12 data (from backup) with L10_RAW data (from new run) into main artifact."""
import json, sys

ARTIFACT = 'experiments/paper_artifacts/2026-05-05_nq_open_base_bge_n200_k5_gpt-4o-mini.json'
BACKUP = 'experiments/paper_artifacts/2026-05-05_nq_open_base_bge_n200_k5_gpt-4o-mini_L10RAW_BACKUP.json'

# Read current artifact (will have L10_RAW after that run completes)
with open(ARTIFACT, encoding='utf-8') as f:
    current = json.load(f)

# Read backup (has L12 data)
with open(BACKUP, encoding='utf-8') as f:
    backup = json.load(f)

# Check what we have
print(f"Current artifact keys: {list(current['results'].keys())}")
print(f"Backup keys: {list(backup['results'].keys())}")

# Merge: add L12 from backup if not in current
if 'L12' not in current['results'] and 'L12' in backup['results']:
    current['results']['L12'] = backup['results']['L12']
    print("Added L12 from backup")
elif 'L12' in current['results']:
    print("L12 already in current, keeping current")

# Write merged result
with open(ARTIFACT, 'w', encoding='utf-8') as f:
    json.dump(current, f, indent=2, ensure_ascii=False)

print(f"\nMerged artifact now has: {list(current['results'].keys())}")
for k, v in current['results'].items():
    a = v['agg']
    print(f"  {k}: EM={a['em_mean']:.4f}, F1={a['f1_mean']:.4f}, hit@5={a['retrieval_hit_k']:.4f}, n={a.get('n_warm', '?')}")
