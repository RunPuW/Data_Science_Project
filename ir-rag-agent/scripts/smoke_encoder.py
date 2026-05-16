import os
import sys

import numpy as np
from dotenv import load_dotenv


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from encoder import EXIT_L10, EXIT_L12, MultiExitEncoder  # noqa: E402


def describe(name: str, vec: np.ndarray) -> None:
    norms = np.linalg.norm(vec, axis=1)
    print(
        f"[OK] {name}: shape={vec.shape} dtype={vec.dtype} "
        f"norm_min={norms.min():.4f} norm_max={norms.max():.4f}"
    )


def main() -> None:
    load_dotenv(os.path.join(ROOT, ".env"))
    encoder = MultiExitEncoder(
        model_path=os.environ["BGE_MODEL_PATH"],
        l10_onnx_path=os.environ["L10_ONNX_MODEL_PATH"],
        device=os.getenv("ENCODER_DEVICE", "cuda"),
    )

    texts = [
        "What is retrieval augmented generation?",
        "Who wrote the novel Pride and Prejudice?",
    ]
    describe(EXIT_L10, encoder.encode(texts, EXIT_L10, batch_size=2))
    describe(EXIT_L12, encoder.encode(texts, EXIT_L12, batch_size=2))

    # TRT EP verification
    active_providers = encoder.ort_session.get_providers()
    print(f"\n[EP] Active ONNX providers: {active_providers}")
    if "TensorrtExecutionProvider" in active_providers:
        print("[EP] TensorrtExecutionProvider is ACTIVE -- TRT acceleration confirmed.")
    elif "CUDAExecutionProvider" in active_providers:
        print("[EP] CUDAExecutionProvider is active (TRT not loaded).")
    else:
        print("[EP] Running on CPU only -- no GPU acceleration.")


if __name__ == "__main__":
    main()
