import json
import random

input_file = r'F:\bge_qat\data\msmarco_ce_query_bucket_cache_allsrc.jsonl'
holdout_file = r'F:\bge_qat\data\v4_mini_g7_holdout.jsonl'
train_file = r'F:\bge_qat\data\msmarco_ce_train_v4.jsonl'

random.seed(42)

# First pass: count lines
print("Counting lines...")
total_lines = 0
with open(input_file, 'r', encoding='utf-8') as f:
    for _ in f:
        total_lines += 1

print(f"Total lines: {total_lines}")

# Select 1000 random indices
holdout_indices = set(random.sample(range(total_lines), 1000))

print("Splitting files...")
holdout_count = 0
train_count = 0

with open(input_file, 'r', encoding='utf-8') as f_in, \
     open(holdout_file, 'w', encoding='utf-8') as f_holdout, \
     open(train_file, 'w', encoding='utf-8') as f_train:
    for i, line in enumerate(f_in):
        if i in holdout_indices:
            f_holdout.write(line)
            holdout_count += 1
        else:
            f_train.write(line)
            train_count += 1
        
        if i % 100000 == 0:
            print(f"Processed {i} lines...")

print(f"Done! Holdout: {holdout_count}, Train: {train_count}")
