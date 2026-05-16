"""Diagnose TRT cache rebuild spikes: find which queries trigger >1s encode."""
import json
import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

SPANS_FILE = os.path.join(ROOT, "readiness", "artifacts", "2026-05-03_otel_spans.json")
ARTIFACT_FILE = os.path.join(ROOT, "readiness", "artifacts", "2026-05-03_readiness_run.json")

with open(SPANS_FILE, encoding="utf-8") as f:
    spans = json.load(f)

with open(ARTIFACT_FILE, encoding="utf-8") as f:
    artifacts = json.load(f)

# Build trace_id -> query lookup from per_query records
# We need to match spans to queries. The trace_id in spans connects to the run.
# Let's look at the encode spans and their parent retrieve spans.

# First, find all encode spans with duration > 1s
spike_spans = []
for s in spans:
    if s["name"] == "rag.retrieve.encode" and s["duration_ms"] > 1000:
        spike_spans.append(s)

print(f"Found {len(spike_spans)} encode spikes (>1s)")
print()

# For each spike, find the parent retrieve span to get query info
retrieve_spans = {s["span_id"]: s for s in spans if s["name"] == "rag.retrieve"}
rewrite_spans = {s["trace_id"]: s for s in spans if s["name"] == "rag.rewrite"}

for spike in spike_spans:
    parent_id = spike["parent_id"]
    exit_mode = spike.get("exit_mode_run", "?")
    duration = spike["duration_ms"]
    trace_id = spike["trace_id"]

    parent = retrieve_spans.get(parent_id, {})
    parent_attrs = parent.get("attributes", {})

    # Try to find the query from the artifact per_query records
    # Match by trace_id isn't directly possible, so let's use the span ordering
    print(f"--- Spike ---")
    print(f"  exit_mode: {exit_mode}")
    print(f"  encode_ms: {duration:.0f}ms")
    print(f"  trace_id:  {trace_id}")
    print(f"  parent attrs: n_retrieved={parent_attrs.get('n_retrieved')}, "
          f"top_score={parent_attrs.get('top_score')}, "
          f"encode_ms={parent_attrs.get('encode_ms')}, "
          f"search_ms={parent_attrs.get('search_ms')}")
    print()

# Now let's estimate seq_len for ALL encode spans by exit_mode
# We can compute from the encode duration: ~30ms for L12 = typical seq_len
# For L10, we need the actual tokenizer output
# Better: look at the per_query data and tokenize to get seq_len

print("=" * 60)
print("Seq_len analysis for ALL L10 queries")
print("=" * 60)

# Get L10 artifact
l10_artifact = None
for art in artifacts:
    if art["exit_mode"] == "L10":
        l10_artifact = art
        break

if l10_artifact:
    from transformers import AutoTokenizer
    model_path = os.environ.get("BGE_MODEL_PATH", "")
    if model_path:
        tok = AutoTokenizer.from_pretrained(model_path)
        for i, rec in enumerate(l10_artifact["per_query"]):
            q = rec["question"]
            # The agent rewrites the query, but for seq_len estimation
            # the original question is close enough
            enc = tok(q, padding=False, truncation=True, max_length=256)
            seq_len = len(enc["input_ids"])

            # Find corresponding encode span duration
            # Use the order: L10 spans are after L12 spans in the file
            l10_enc_spans = [s for s in spans
                             if s["name"] == "rag.retrieve.encode"
                             and s.get("exit_mode_run") == "L10"]
            enc_ms = l10_enc_spans[i]["duration_ms"] if i < len(l10_enc_spans) else -1
            is_spike = enc_ms > 1000

            marker = " *** SPIKE ***" if is_spike else ""
            print(f"  Q{i+1:2d}  seq_len={seq_len:3d}  encode={enc_ms:8.1f}ms{marker}")
    else:
        print("  [WARN] BGE_MODEL_PATH not set, cannot compute seq_len")
        print("  Falling back to query length heuristic")
        for i, rec in enumerate(l10_artifact["per_query"]):
            q = rec["question"]
            # Rough estimate: ~4 chars per token
            est_seq_len = len(q) // 4 + 2  # +2 for [CLS], [SEP]
            l10_enc_spans = [s for s in spans
                             if s["name"] == "rag.retrieve.encode"
                             and s.get("exit_mode_run") == "L10"]
            enc_ms = l10_enc_spans[i]["duration_ms"] if i < len(l10_enc_spans) else -1
            is_spike = enc_ms > 1000
            marker = " *** SPIKE ***" if is_spike else ""
            print(f"  Q{i+1:2d}  ~seq_len={est_seq_len:3d}  encode={enc_ms:8.1f}ms{marker}")
