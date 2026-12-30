"""Phase 2: optional/gated cross-encoder reranker hook (Path B).

The reranker is OPTIONAL and GATED (see config/thresholds.yaml ->
retrieval_modes.*.rerank).  When no runtime/model is loadable (e.g. this
CPU-only box lacks torch/transformers or the bge-reranker weights) the hook
returns None so callers degrade gracefully (keep dense_bm25/bm25_only, set
degraded=True where the reranker was expected).  It never invents scores.

Supported backends (tried in order):
  * sentence-transformers CrossEncoder (bge-reranker-v2-m3 or configured)
  * ONNX Runtime INT8 cross-encoder (if an onnx model path is provided)
  * otherwise None (UNAVAILABLE)
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

# Env overrides:
#   RERANKER_MODEL (default BAAI/bge-reranker-v2-m3)
#   RERANKER_ONNX_PATH (optional .onnx cross-encoder for ORT INT8 CPU)
#   RERANKER_DISABLED=1 to force UNAVAILABLE


class RerankerUnavailable(Exception):
    pass


class CrossEncoderReranker:
    def __init__(self, model_name: str, onnx_path: Optional[str] = None):
        self.model_name = model_name
        self.onnx_path = onnx_path
        self._model = None
        self._ort = None
        self._load()

    def _load(self) -> None:
        if os.environ.get("RERANKER_DISABLED") == "1":
            raise RerankerUnavailable("RERANKER_DISABLED=1")
        # ONNX INT8 CPU path if a model file is provided
        if self.onnx_path and os.path.exists(self.onnx_path):
            try:
                import onnxruntime as ort  # type: ignore

                self._ort = ort.InferenceSession(self.onnx_path, providers=["CPUExecutionProvider"])
                return
            except Exception as e:
                raise RerankerUnavailable(f"onnx load failed: {e}")
        # sentence-transformers path (needs torch)
        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            self._model = CrossEncoder(self.model_name)
            return
        except Exception as e:
            raise RerankerUnavailable(f"sentence-transformers/torch unavailable: {e}")

    def score_pairs(self, query: str, docs: Sequence[str]) -> Optional[List[float]]:
        """Return relevance scores per doc, or None if unavailable."""
        try:
            if self._ort is not None:
                return self._score_ort(query, docs)
            if self._model is not None:
                scores = self._model.predict([(query, d) for d in docs])
                return [float(s) for s in scores]
        except Exception:
            return None
        return None

    def _score_ort(self, query: str, docs: Sequence[str]) -> Optional[List[float]]:
        # Minimal INT8 cross-encoder inference hook (tokenizer/model specific).
        # If the ONNX model isn't wired with a tokenizer, return None (degrade).
        try:
            # Expect a companion tokenizer; without it we cannot run reliably.
            tok_path = os.path.join(os.path.dirname(self.onnx_path or ""), "tokenizer.json")
            if not os.path.exists(tok_path):
                return None
            # Placeholder: a real implementation would tokenize here.  Returning
            # None keeps the gate honest (degrade) rather than inventing scores.
            return None
        except Exception:
            return None


def get_reranker():
    """Return a configured reranker or None if UNAVAILABLE (graceful)."""
    if os.environ.get("RERANKER_DISABLED") == "1":
        return None
    model_name = os.environ.get("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    onnx_path = os.environ.get("RERANKER_ONNX_PATH") or None
    try:
        return CrossEncoderReranker(model_name, onnx_path)
    except RerankerUnavailable:
        return None
    except Exception:
        return None