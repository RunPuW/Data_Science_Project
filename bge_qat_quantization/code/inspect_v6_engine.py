import tensorrt as trt
import os
from pathlib import Path

def inspect_engine(engine_path):
    logger = trt.Logger(trt.Logger.INFO)
    with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
    
    if not engine:
        print("Failed to load engine.")
        return

    print(f"Engine: {engine_path}")
    print(f"Number of layers: {engine.num_layers}")
    
    int8_layers = 0
    total_layers = 0
    gemm_int8 = 0
    gemm_total = 0
    
    inspector = engine.create_engine_inspector()
    for i in range(engine.num_layers):
        try:
            info = inspector.get_layer_information(i, trt.LayerInformationFormat.JSON)
        except AttributeError:
            # Fallback for older or different 10.x minor versions
            info = inspector.get_layer_info(i, trt.LayerInformationFormat.JSON)
        # The JSON contains precision information
        if '"precision": "int8"' in info.lower():
            int8_layers += 1
            if "gemm" in info.lower() or "matmul" in info.lower():
                gemm_int8 += 1
        
        if "gemm" in info.lower() or "matmul" in info.lower():
            gemm_total += 1
        total_layers += 1

    print(f"Total layers: {total_layers}")
    print(f"INT8 layers: {int8_layers}")
    print(f"GEMM Total: {gemm_total}")
    print(f"GEMM INT8: {gemm_int8}")
    
    if gemm_total > 0:
        print(f"INT8 GEMM ratio: {gemm_int8/gemm_total:.2%}")

if __name__ == "__main__":
    # Find the latest engine in eval_cache
    cache_dir = Path("F:/bge_qat/eval_cache/trt_engines_v6/v6_int8")
    engines = list(cache_dir.glob("*.engine"))
    if not engines:
        # Check other names
        engines = list(cache_dir.glob("TensorrtExecutionProvider_cache*"))
    
    if engines:
        latest_engine = max(engines, key=os.path.getmtime)
        inspect_engine(latest_engine)
    else:
        print("No engine found in cache.")
