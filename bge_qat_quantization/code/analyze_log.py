import re

def analyze_log(log_path):
    with open(log_path, 'rb') as f:
        content = f.read()
    
    # Try multiple decodings
    text = ""
    for enc in ['utf-16', 'utf-8', 'ascii']:
        try:
            text = content.decode(enc)
            if "TensorRT" in text or "T e n s o r R T" in text:
                print(f"Successfully decoded with {enc}")
                break
        except:
            continue
    
    if not text:
        text = content.decode('utf-8', errors='ignore')

    # Remove ALL whitespace to find patterns regardless of spacing
    compact = re.sub(r'\s+', '', text)
    
    # In TRT 10.x, look for precision and tactic
    # Example: "Precision: Int8" or "Precision: Int8"
    int8_count = len(re.findall(r'INT8', compact, re.IGNORECASE))
    gemm_count = len(re.findall(r'GEMM|MatMul', compact, re.IGNORECASE))
    
    # Count specific "Precision:Int8" matches
    p_int8 = len(re.findall(r'Precision:Int8', compact, re.IGNORECASE))
    
    # Also look for "Tactic:"
    tactic_count = len(re.findall(r'Tactic:', compact, re.IGNORECASE))

    print(f"Log: {log_path}")
    print(f"Total INT8 occurrences: {int8_count}")
    print(f"Total GEMM/MatMul occurrences: {gemm_count}")
    print(f"Specific 'Precision:Int8' count: {p_int8}")
    print(f"Total 'Tactic:' occurrences: {tactic_count}")

if __name__ == "__main__":
    analyze_log("F:/bge_qat/benchmark_v6_full.log")
