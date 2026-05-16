import os
import importlib.util
from typing import Iterable, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def configure_native_dll_paths() -> List[str]:
    """
    Make TensorRT/CUDA runtime DLLs visible to ONNX Runtime on Windows.

    The TensorRT PyPI wheels put DLLs in site-packages/tensorrt_libs, which is
    not always on PATH. ONNX Runtime's TensorRT provider needs those DLLs while
    loading onnxruntime_providers_tensorrt.dll.
    """
    added = []
    candidates = []

    trt_spec = importlib.util.find_spec("tensorrt")
    if trt_spec and trt_spec.origin:
        candidates.append(
            os.path.abspath(os.path.join(os.path.dirname(trt_spec.origin), "..", "tensorrt_libs"))
        )

    torch_spec = importlib.util.find_spec("torch")
    if torch_spec and torch_spec.origin:
        candidates.append(os.path.join(os.path.dirname(torch_spec.origin), "lib"))

    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for path in candidates:
        if not os.path.isdir(path):
            continue
        if path not in path_parts:
            os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(path)
        except (AttributeError, FileNotFoundError, OSError):
            pass
        added.append(path)

    return added


configure_native_dll_paths()

import onnxruntime as ort


EXIT_L12 = "L12"
EXIT_L10 = "L10"
EXIT_L10_RAW = "L10_RAW"
EXIT_L12_INT8 = "L12_INT8"


class MultiExitEncoder:
    """
    Multi-exit encoder for Milvus retrieval.

    Modes:
      L12      - Transformer hidden_states[12][:, 0] (PyTorch, full forward)
      L10      - Probe model L10 with head, QDQ INT8 ONNX (requires l10_onnx_path)
      L10_RAW  - Transformer hidden_states[10][:, 0] (PyTorch, no probe head)
      L12_INT8 - Quantized L12 ONNX (requires l12_int8_path)
    """

    def __init__(
        self,
        model_path: str,
        l10_onnx_path: Optional[str] = None,
        l12_int8_path: Optional[str] = None,
        device: str = "cuda",
        max_length: int = 256,
        onnx_providers: Optional[List[str]] = None,
    ):
        self.model_path = model_path
        self.l10_onnx_path = l10_onnx_path
        self.max_length = max_length
        self.device = self._resolve_torch_device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(
            model_path,
            output_hidden_states=True,
        ).to(self.device).eval()

        # L10 ONNX session (probe model, optional for base BGE)
        self.ort_session = None
        self.ort_input_names = set()
        self.ort_output_name = None
        if l10_onnx_path:
            self.ort_session = self._build_ort_session(l10_onnx_path, onnx_providers)
            self.ort_input_names = {item.name for item in self.ort_session.get_inputs()}
            self.ort_output_name = self.ort_session.get_outputs()[0].name

        # L12 INT8 ONNX session (v6 quantized, optional)
        self.l12_int8_session = None
        self.l12_int8_input_names = set()
        self.l12_int8_output_name = None
        if l12_int8_path:
            self.l12_int8_session = self._build_ort_session(l12_int8_path, onnx_providers)
            self.l12_int8_input_names = {item.name for item in self.l12_int8_session.get_inputs()}
            self.l12_int8_output_name = self.l12_int8_session.get_outputs()[0].name

        print(f"[OK] MultiExitEncoder loaded on {self.device} from {model_path}")
        if self.ort_session:
            print(f"[OK] L10 ONNX loaded: {l10_onnx_path}")
        if self.l12_int8_session:
            print(f"[OK] L12 INT8 ONNX loaded: {l12_int8_path}")

    def warmup_trt_shapes(
        self, seq_lens: tuple = (8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256), batch: int = 1
    ) -> None:
        """Pre-build TRT engines for common sequence lengths."""
        if not self.ort_session:
            return
        if "TensorrtExecutionProvider" not in self.ort_session.get_providers():
            return
        print("[warmup] Pre-building TRT engines for common shapes...")
        dummy = "the " * 250
        for L in seq_lens:
            text = dummy[: L * 4]
            self.encode([text] * batch, exit_mode=EXIT_L10)
            print(f"  [warmup] seq_len ~{L} done")
        print("[warmup] TRT engine cache populated.")

    @staticmethod
    def _resolve_torch_device(device: str) -> str:
        if device == "cuda" and not torch.cuda.is_available():
            print("[WARN] CUDA requested but unavailable for PyTorch; falling back to CPU.")
            return "cpu"
        return device

    @staticmethod
    def _build_ort_session(path: str, providers: Optional[List[str]]) -> ort.InferenceSession:
        if not os.path.exists(path):
            raise FileNotFoundError(f"L10 ONNX model not found: {path}")

        # Allow explicit provider override via environment variable
        env_provider = os.environ.get("ONNX_PROVIDER")
        if env_provider:
            available = set(ort.get_available_providers())
            if env_provider not in available:
                raise RuntimeError(
                    f"ONNX_PROVIDER={env_provider} is not available. "
                    f"Available: {sorted(available)}"
                )
            session = ort.InferenceSession(path, providers=[env_provider])
            active = session.get_providers()[0]
            if active != env_provider:
                raise RuntimeError(
                    f"ONNX_PROVIDER={env_provider} requested, but ORT activated {active}. "
                    f"This usually means the runtime DLLs are missing."
                )
            print(f"[INFO] Using {active} (from ONNX_PROVIDER)")
            return session

        provider_order = providers or [
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
        available = set(ort.get_available_providers())
        provider_order = [p for p in provider_order if p in available]

        try:
            session = ort.InferenceSession(path, providers=provider_order)
        except RuntimeError:
            print(f"[WARN] Providers {provider_order} failed, falling back to CPUExecutionProvider")
            session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

        # Assert the actually activated provider matches expectation
        active = session.get_providers()[0]
        expected = provider_order[0] if provider_order else None
        if expected and active != expected:
            print(f"[WARN] Requested {expected}, ORT activated {active} instead.")
            print(f"[WARN] All active providers: {session.get_providers()}")
            if expected == "TensorrtExecutionProvider":
                print(
                    "[WARN] TRT activation failed. Check nvinfer DLLs are in PATH. "
                    "L10 latency numbers will NOT reflect INT8 TRT deployment."
                )

        return session

    def _tokenize(self, texts: List[str]):
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

    @staticmethod
    def _normalize_np(vec: np.ndarray) -> np.ndarray:
        vec = vec.astype(np.float32, copy=False)
        norm = np.linalg.norm(vec, axis=1, keepdims=True)
        return vec / np.clip(norm, a_min=1e-12, a_max=None)

    @torch.no_grad()
    def _forward_l12(self, texts: List[str]) -> np.ndarray:
        enc = self._tokenize(texts).to(self.device)
        hidden_states = self.model(**enc).hidden_states
        vec = hidden_states[12][:, 0]
        return F.normalize(vec, p=2, dim=-1).cpu().float().numpy()

    def _forward_l10_onnx(self, texts: List[str]) -> np.ndarray:
        if not self.ort_session:
            raise RuntimeError("L10 ONNX session not initialized (l10_onnx_path was not provided)")
        enc = self._tokenize(texts)
        ort_inputs = {}
        for name in self.ort_input_names:
            if name in enc:
                ort_inputs[name] = enc[name].cpu().numpy().astype(np.int64)

        missing = self.ort_input_names.difference(ort_inputs)
        if missing:
            raise RuntimeError(f"Tokenizer did not produce required ONNX inputs: {sorted(missing)}")

        vec = self.ort_session.run([self.ort_output_name], ort_inputs)[0]
        return self._normalize_np(vec)

    @torch.no_grad()
    def _forward_l10_raw(self, texts: List[str]) -> np.ndarray:
        enc = self._tokenize(texts).to(self.device)
        hidden_states = self.model(**enc).hidden_states
        vec = hidden_states[10][:, 0]
        return F.normalize(vec, p=2, dim=-1).cpu().float().numpy()

    def _forward_l12_int8(self, texts: List[str]) -> np.ndarray:
        if not self.l12_int8_session:
            raise RuntimeError("L12 INT8 session not initialized (l12_int8_path was not provided)")
        enc = self._tokenize(texts)
        ort_inputs = {}
        for name in self.l12_int8_input_names:
            if name in enc:
                ort_inputs[name] = enc[name].cpu().numpy().astype(np.int64)

        missing = self.l12_int8_input_names.difference(ort_inputs)
        if missing:
            raise RuntimeError(f"Tokenizer did not produce required ONNX inputs: {sorted(missing)}")

        vec = self.l12_int8_session.run([self.l12_int8_output_name], ort_inputs)[0]
        return self._normalize_np(vec)

    def _forward_batch(self, texts: List[str], exit_mode: str) -> np.ndarray:
        if exit_mode == EXIT_L12:
            return self._forward_l12(texts)
        if exit_mode == EXIT_L10:
            return self._forward_l10_onnx(texts)
        if exit_mode == EXIT_L10_RAW:
            return self._forward_l10_raw(texts)
        if exit_mode == EXIT_L12_INT8:
            return self._forward_l12_int8(texts)
        raise ValueError(
            f"exit_mode must be '{EXIT_L12}', '{EXIT_L10}', '{EXIT_L10_RAW}', or '{EXIT_L12_INT8}', got: {exit_mode}"
        )

    def encode(
        self,
        texts: List[str],
        exit_mode: str,
        batch_size: int = 64,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, 768), dtype=np.float32)

        batches: Iterable[int] = range(0, len(texts), batch_size)
        if show_progress_bar:
            batches = tqdm(batches, desc=f"Encoding [{exit_mode}]")

        return np.concatenate(
            [self._forward_batch(texts[start : start + batch_size], exit_mode) for start in batches],
            axis=0,
        ).astype(np.float32, copy=False)
