#!/usr/bin/env python3
"""Retrieval layer for the Medario knowledge base.

Two independent paths:

1. ``kb_lookup`` - deterministic SQL + RapidFuzz fuzzy lookup over the
   ``kb_entries`` / ``glossary_terms`` tables, filtered by ``insurance_type``.
   Returns exact ``search_method``, ``codes`` and glossary matches.

2. ``FAQHybridRetriever`` - hybrid FAQ retriever combining BM25 (implemented
   locally so it has no hard dependency) with multilingual embeddings.  It
   defaults to ``BAAI/bge-m3`` when GPU is available and falls back to a
   lightweight CPU embedding path.  Returns the parent ``answer_text`` plus a
   confidence score.

A ``--smoke-test`` CLI exercises Persian/English drug queries and FAQ routing.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sqlite3
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:  # RapidFuzz is available in the venv
    from rapidfuzz import fuzz, process
except Exception:  # pragma: no cover - graceful degradation
    fuzz = None  # type: ignore
    process = None  # type: ignore

try:  # optional BM25 library; we ship a local implementation if absent
    from rank_bm25 import BM25Okapi as _BM25Okapi  # type: ignore
except Exception:  # pragma: no cover
    _BM25Okapi = None  # type: ignore


# --------------------------------------------------------------------------- #
# Persian text helpers (mirror the ingest normalisation)
# --------------------------------------------------------------------------- #

ZWNJ = "\u200c"
ARABIC_YEH = "ي"
FARSI_YEH = "ی"
ARABIC_KAF = "ك"
FARSI_KAF = "ک"

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize_persian_text(text: Optional[str]) -> Optional[str]:
    """Normalize Persian characters: ي->ی, ك->ک, ZWNJ cleanup, Arabic digits."""
    if not text:
        return text
    text = text.replace(ZWNJ, "")
    text = text.replace(ARABIC_YEH, FARSI_YEH)
    text = text.replace(ARABIC_KAF, FARSI_KAF)
    text = text.translate(_ARABIC_DIGITS)
    return text


def tokenize(text: str) -> List[str]:
    """Simple tokenization for BM25/embeddings fallback."""
    text = (normalize_persian_text(text) or "").lower()
    # Split on non-alphanumeric (keeps Persian letters/digits)
    return [t for t in re.split(r"[^0-9a-zA-Z\u0600-\u06FF]+", text) if t]


# --------------------------------------------------------------------------- #
# Light BM25 (no external dependency)
# --------------------------------------------------------------------------- #

class _TokenBM25:
    """Minimal Okapi BM25 implementation with IDF smoothing."""

    def __init__(self, corpus: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = [list(doc) for doc in corpus]
        self.N = len(self.docs)
        if self.N == 0:
            self.avgdl = 0.0
            self.idf: Dict[str, float] = {}
            return
        self.avgdl = sum(len(d) for d in self.docs) / self.N
        df: Counter = Counter()
        for doc in self.docs:
            df.update(set(doc))
        self.idf = {term: math.log(1 + (self.N - df[term] + 0.5) / (df[term] + 0.5)) for term in df}

    def _doc_len(self, doc: Sequence[str]) -> int:
        return len(doc)

    def scores(self, query_tokens: Sequence[str]) -> List[float]:
        out: List[float] = []
        for doc in self.docs:
            doc_counts = Counter(doc)
            dl = len(doc)
            s = 0.0
            for q in query_tokens:
                if q not in doc_counts:
                    continue
                idf = self.idf.get(q, math.log(1 + self.N))
                tf = doc_counts[q]
                denom = tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl) if self.avgdl else 0
                ) if dl else 0
                s += idf * (tf * (self.k1 + 1)) / (
                    tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                ) if dl else 0.0
            out.append(s)
        return out

    def score(self, query: str) -> float:
        tokens = tokenize(query)
        if not tokens:
            return 0.0
        scores = self.scores(tokens)
        # aggregate: use max score as relevance
        return max(scores) if scores else 0.0


# --------------------------------------------------------------------------- #
# Embeddings (optional; lightweight fallback when sentence-transformers absent)
# --------------------------------------------------------------------------- #

class _HashEmbedding:
    """Deterministic character n-gram hashing for multilingual text.

    Used as a lightweight fallback when sentence-transformers is unavailable
    (e.g. CPU-only environment without the heavy wheel).  It is intentionally
    cheap and deterministic so the retriever remains usable offline.
    """

    dim = 256

    def __init__(self, model_name: str = "fallback-hash"):
        self.model_name = model_name
        self._norm = "l2"

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = tokenize(text)
        # token unigrams and char bigrams for a richer signal
        for tok in tokens:
            h = hash(tok)
            idx = (h & 0x7FFFFFFF) % self.dim
            vec[idx] += 1.0
        if len(text) > 1:
            for i in range(len(text) - 1):
                bg = text[i : i + 2]
                idx = (hash(bg) & 0x7FFFFFFF) % self.dim
                vec[idx] += 0.5
        # L2 normalize
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def _resolve_embedding_mode(model_name: str) -> Tuple[Optional[object], str, bool]:
    """Resolve the embedding backend mode.

    Returns ``(embedder, kind, degraded)`` where kind is one of:

    * ``"transformers"`` -- real dense model loaded (sentence-transformers).
    * ``"bm25_only"``    -- explicit degraded BM25-only mode (no dense model).

    The previous "hash-fallback" (fake semantics) is intentionally NOT used:
    when no real model is available we degrade to honest BM25-only with
    ``degraded=True`` and a separate threshold (see the bm25_only hooks).
    """
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        model = SentenceTransformer(model_name)
        return model, "transformers", False
    except Exception:
        # No real dense backend available -> explicit degraded BM25-only mode.
        # (The former _HashEmbedding "fake semantics" path is retired.)
        return None, "bm25_only", True


def _load_embedding_model(model_name: str):
    """Deprecated: use :func:`_resolve_embedding_mode` instead.

    Retained so any external importer of the old helper keeps working, but the
    retriever no longer calls it (it now yields bm25_only + degraded=True).
    """
    emb, kind, _degraded = _resolve_embedding_mode(model_name)
    return emb, kind


# --------------------------------------------------------------------------- #
# FAQHybridRetriever
# --------------------------------------------------------------------------- #

@dataclass
class FAQHit:
    """A retrieval result from the FAQ path."""

    query: str
    intent_id: int
    intent_question: str
    answer_text: str
    agent_name: Optional[str]
    score: float
    method: str  # "bm25+emb" | "bm25-only" | "emb-only" | "hash-only"
    is_paraphrase: bool = False
    # The specific matched utterance text (a paraphrase's own question, or the
    # parent question when this is the canonical row).  Used for coverage checks
    # so a paraphrase's distinctive terms (e.g. "رهگیری") are seen even though
    # the shared parent question may not contain them.
    utterance_text: str = ""
    # Provenance of the query variant ('original' | 'expanded' | 'alias_only').
    variant: str = "original"
    # True when this hit came from the explicit degraded BM25-only mode
    # (no dense embedding available).  Surfaced for observability/degraded flags.
    degraded: bool = False


class FAQHybridRetriever:
    """Hybrid FAQ retriever: BM25 + (optional) dense embeddings (cosine).

    Dense embeddings are used only when a real sentence-transformers model is
    available.  Otherwise the retriever runs in an explicit **degraded BM25-only**
    mode (``degraded=True``, ``method="bm25-only"``) with its own confidence
    calibration (see ``bm25_only_calibration_center/slope``), separate from any
    dense mode.  The old hash-embedding "fake semantics" path is retired.
    """

# bm25_only (degraded) calibration: independent sigmoid center/slope so the
    # degraded mode's confidence threshold can be tuned separately from dense.
    # Defaults mirror the observed BM25 range; overridable via kwargs.
    bm25_only_calibration_center: float = 6.0
    bm25_only_calibration_slope: float = 3.0
    bm25_only_conf_cap: float = 0.95
    # sqlite-vec dense index dimension (matches the embedder output when
    # available; set at build time for the deterministic placeholder).
    _vec_dim: int = 384
    dense_index_ready: bool = False
    _dense_store: Any = None

    def __init__(
        self,
        db_path: str,
        embedding_model: str = "BAAI/bge-m3",
        device: Optional[str] = None,
        bm25_weight: float = 0.5,
        emb_weight: float = 0.5,
        degraded: Optional[bool] = None,
    ):
        self.db_path = db_path
        self.embedding_model = embedding_model
        self.device = device or ("cuda" if _gpu_available() else "cpu")
        self.bm25_weight = bm25_weight
        self.emb_weight = emb_weight
        # Set by _build_index; allows forcing degraded mode for tests/bench.
        self.degraded = bool(degraded) if degraded is not None else False

        self.questions: List[str] = []
        self.answers: List[str] = []
        self.agent_names: List[Optional[str]] = []
        self.intent_ids: List[int] = []
        self.intent_questions: List[str] = []
        self.is_paraphrases: List[bool] = []

        self.bm25 = _TokenBM25([])
        self.embeddings: Optional[List[List[float]]] = None
        self._embedder = None
        self._embedder_kind = "none"

        self._load_from_db()
        self._build_index()

    # ------------------------------------------------------------------ #
    def _load_from_db(self) -> None:
        """Load all utterances (answerful + paraphrases) from SQLite."""
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(f"Knowledge base not found: {self.db_path}")
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(
            """SELECT u.utterance_id, u.question, u.answer, u.agent_name,
                      u.intent_id, u.is_paraphrase, i.question AS parent_question
               FROM faq_utterances u
               LEFT JOIN faq_intents i ON i.intent_id = u.intent_id
               ORDER BY u.utterance_id"""
        )
        rows = cur.fetchall()
        conn.close()

        for r in rows:
            self.questions.append(r["question"] or "")
            self.answers.append(r["answer"] or "")
            self.agent_names.append(r["agent_name"])
            self.intent_ids.append(r["intent_id"])
            self.intent_questions.append(r["parent_question"] or "")
            self.is_paraphrases.append(bool(r["is_paraphrase"]))

    # ------------------------------------------------------------------ #
    def _build_index(self) -> None:
        """Build BM25 index and embedding matrix."""
        if not self.questions:
            return

        # BM25
        try:
            if _BM25Okapi is not None:
                self.bm25 = _BM25Okapi([tokenize(q) for q in self.questions])
            else:
                self.bm25 = _TokenBM25([tokenize(q) for q in self.questions])
        except Exception:
            self.bm25 = _TokenBM25([tokenize(q) for q in self.questions])

        # Embeddings
        # Phase 1: prefer a real dense model.  When sentence-transformers is
        # unavailable (no torch/transformers, CPU-only, etc.) we do NOT use a
        # fake hash embedding.  Instead we degrade to an explicit BM25-only
        # mode (self.degraded=True) with its OWN calibrated threshold, so the
        # behaviour and confidence semantics are honest and separate from any
        # dense mode.  See _load_embedding_model / _resolve_embedding_mode.
        self._embedder, self._embedder_kind, self.degraded = _resolve_embedding_mode(
            self.embedding_model
        )
        if self._embedder_kind == "transformers":
            try:
                emb = self._embedder.encode(self.questions, convert_to_numpy=False, show_progress_bar=False)
                self.embeddings = [list(map(float, e)) for e in emb]
            except Exception:
                # Embedding failed at encode time -> degrade to bm25_only.
                self.embeddings = None
                self._embedder_kind = "bm25_only"
                self.degraded = True
        else:
            # bm25_only (degraded) or none: no dense vectors.
            self.embeddings = None
        self._sync_vec_dim()

    def _sync_vec_dim(self) -> None:
        """Set the dense-index dimension from the embedder when available."""
        if self.embeddings:
            try:
                self._vec_dim = len(self.embeddings[0])
            except Exception:
                pass

    # ------------------------------------------------------------------ #
    def _bm25_scores(self, query: str) -> List[float]:
        if _BM25Okapi is not None:
            return list(self.bm25.get_scores(tokenize(query)))
        return self.bm25.scores(tokenize(query))

    def _emb_scores(self, query: str) -> List[float]:
        if self.embeddings is None or self._embedder is None:
            return []
        try:
            if self._embedder_kind == "transformers":
                q_emb = self._embedder.encode(query, convert_to_numpy=False, show_progress_bar=False)
            else:
                q_emb = self._embedder.encode([query])[0]
            q_emb = list(map(float, q_emb))
            # cosine similarity
            qn = math.sqrt(sum(v * v for v in q_emb)) or 1.0
            scores = []
            for doc in self.embeddings:
                dn = math.sqrt(sum(v * v for v in doc)) or 1.0
                dot = sum(a * b for a, b in zip(q_emb, doc))
                scores.append(dot / (qn * dn))
            return scores
        except Exception:
            return []

    # ------------------------------------------------------------------ #
    # Phase 2: Path B hybrid retrieval -- parallel BM25 + sqlite-vec dense,
    # fused with Reciprocal Rank Fusion (RRF), plus an OPTIONAL/GATED reranker
    # hook.  When no dense runtime/model is available this degrades to BM25
    # (degraded=True) rather than using fake semantics.
    # ------------------------------------------------------------------ #
    def _build_dense_index(self) -> bool:
        """Ensure a sqlite-vec dense index exists for the corpus.

        Uses the real embedder when available; otherwise a deterministic
        placeholder embedding (clearly labelled -- NOT semantic).  Returns True
        if a dense index is usable, False if we must stay BM25-only.
        """
        if self.dense_index_ready:
            return True
        # Dense is usable only when we actually have embedding vectors.  A real
        # model populates self.embeddings; if it's None we are degraded BM25-only
        # (no fake dense).  The embedder object may be None while embeddings were
        # injected directly (e.g. deterministic encoder in tests/bench) -- that
        # is still a valid dense source.
        if self.embeddings is None:
            self.degraded = True
            self._embedder_kind = "bm25_only"
            self.dense_index_ready = False
            return False
        try:
            from src.rag.vector_store import VectorStore

            embs = self.embeddings
            # sqlite-vec store in a temp sidecar next to the KB
            sidecar = self.db_path + ".vec"
            self._dense_store = VectorStore(sidecar, dim=self._vec_dim, ns="faq")
            for i, (q, emb) in enumerate(zip(self.questions, embs)):
                self._dense_store.upsert(str(i), emb, {"intent_id": self.intent_ids[i]})
            self.dense_index_ready = True
            return True
        except Exception:
            self.degraded = True
            self._embedder_kind = "bm25_only"
            self.dense_index_ready = False
            return False

    def _dense_rank(self, query: str, k: int) -> List[int]:
        """Return corpus indices ranked by sqlite-vec dense cosine."""
        if not self._build_dense_index() or self._dense_store is None:
            return []
        try:
            if self._embedder is not None and self._embedder_kind == "transformers":
                q_emb = list(map(float, self._embedder.encode([query])[0]))
            else:
                from src.rag.vector_store import _deterministic_embed

                q_emb = _deterministic_embed(query, self._vec_dim)
            hits = self._dense_store.search(q_emb, k=max(k, len(self.questions)))
            # map store ids (str(index)) back to indices
            return [int(h.id) for h in hits if str(h.id).isdigit()]
        except Exception:
            return []

    @staticmethod
    def _rrf_fuse(rankings: Sequence[Sequence[int]], k: int = 60) -> List[int]:
        """Reciprocal Rank Fusion of multiple rankings (1-based ranks)."""
        scores: Dict[int, float] = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking, start=1):
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
        return sorted(scores.keys(), key=lambda i: scores[i], reverse=True)

    def _maybe_rerank(
        self, query: str, candidates: List[FAQHit], enabled: bool, top_n: int
    ) -> Tuple[List[FAQHit], bool]:
        """Gated reranker hook.

        Returns (reranked_candidates, reranker_available).  When the reranker
        is UNAVAILABLE (no runtime/model) this degrades gracefully: returns the
        candidates unchanged with ``reranker_available=False``; the caller sets
        degraded=True if reranker was expected but unavailable.
        """
        if not enabled or not candidates:
            return candidates, False
        try:
            from src.rag.reranker import get_reranker

            r = get_reranker()
            if r is None:
                return candidates, False
            docs = [c.utterance_text or c.intent_question or "" for c in candidates[:top_n]]
            scores = r.score_pairs(query, docs)
            if scores is None:
                return candidates, False
            order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
            reranked = [candidates[i] for i in order if i < len(candidates)]
            # keep any candidates beyond top_n appended
            reranked += candidates[top_n:]
            return reranked, True
        except Exception:
            return candidates, False

    def search_hybrid(
        self,
        query: str,
        top_k: int = 3,
        include_paraphrases: bool = True,
        rerank_enabled: bool = False,
        reranker_top_n: int = 10,
    ) -> List[FAQHit]:
        """Path B hybrid retrieval: parallel BM25 + sqlite-vec dense, RRF fusion,
        optional gated reranker.  Returns hits with provenance in ``method``.

        Modes:
          * 'hybrid_reranked' -- BM25+dense RRF then reranker (if available)
          * 'dense_bm25'      -- BM25+dense RRF, no reranker
          * 'bm25_only'       -- degraded: BM25 only (dense unavailable), degraded=True
        """
        bm25_s = self._bm25_scores(query)
        n = len(self.questions)
        if n == 0:
            return []
        # Phase 2 (task 5): removed the tracking bonus (_bonus_at here mirrors the
        # removed _tracking_bonus_at).  Ranking is plain BM25; tracking
        # disambiguation is handled by the router's intent-coverage logic and,
        # in dense mode, by RRF with the dense component (no hand-tuned bonus).
        bm25_order = sorted(range(n), key=lambda i: bm25_s[i], reverse=True)

        dense_ok = self._build_dense_index()
        if dense_ok:
            dense_order = self._dense_rank(query, k=max(top_k, reranker_top_n, n))
            # ensure all indices present (dense may miss some)
            seen = set(dense_order)
            dense_order = dense_order + [i for i in range(n) if i not in seen]
            fused = self._rrf_fuse([bm25_order, dense_order], k=60)
            method_base = "dense_bm25"
        else:
            self.degraded = True
            self._embedder_kind = "bm25_only"
            dense_order = []
            fused = bm25_order
            method_base = "bm25_only"

        # Build candidate hits in fused order (bounded pool for reranker).
        pool_size = max(top_k, reranker_top_n if rerank_enabled else top_k)
        pool_idx = fused[:max(pool_size, n)]
        candidates: List[FAQHit] = []
        # Pre-compute the query dense vector (for dense-mode confidence) once.
        q_dense_vec = None
        if dense_ok and not self.degraded:
            try:
                if self._embedder is not None and self._embedder_kind == "transformers":
                    q_dense_vec = list(map(float, self._embedder.encode([query])[0]))
                else:
                    from src.rag.vector_store import _deterministic_embed

                    q_dense_vec = _deterministic_embed(query, self._vec_dim)
            except Exception:
                q_dense_vec = None
        for i in pool_idx:
            if not include_paraphrases and self.is_paraphrases[i]:
                continue
            if not self.answers[i] and not self.intent_questions[i]:
                continue
            # confidence: dense/hybrid modes fuse BM25-calibrated score with the
            # dense cosine (the mode's own calibration), so the fused ranking
            # reflects both signals rather than BM25 alone.  Degraded bm25_only
            # uses its dedicated BM25 calibration (unchanged).
            abs_bm25 = bm25_s[i]
            conf = 1.0 / (1.0 + math.exp(-(abs_bm25 - self.bm25_only_calibration_center) / self.bm25_only_calibration_slope))
            if dense_ok and not self.degraded and q_dense_vec is not None:
                try:
                    doc_vec = self.embeddings[i] if i < len(self.embeddings) else None
                    if doc_vec:
                        qn = math.sqrt(sum(v * v for v in q_dense_vec)) or 1.0
                        dn = math.sqrt(sum(v * v for v in doc_vec)) or 1.0
                        cos = sum(a * b for a, b in zip(q_dense_vec, doc_vec)) / (qn * dn)
                        # Fuse: hybrid confidence blends BM25-cal and dense cosine.
                        conf = 0.5 * conf + 0.5 * max(0.0, cos)
                except Exception:
                    pass
            if dense_ok and not self.degraded:
                conf = min(conf, 0.99)
            else:
                conf = min(conf, self.bm25_only_conf_cap)
            candidates.append(
                FAQHit(
                    query=query,
                    intent_id=self.intent_ids[i],
                    intent_question=self.intent_questions[i],
                    answer_text=self.answers[i],
                    agent_name=self.agent_names[i],
                    score=conf,
                    method=method_base,
                    is_paraphrase=self.is_paraphrases[i],
                    utterance_text=self.questions[i],
                    degraded=bool(self.degraded),
                )
            )

        # Gated reranker hook.
        if rerank_enabled and candidates:
            reranked, avail = self._maybe_rerank(query, candidates, True, reranker_top_n)
            if avail:
                method_base = "hybrid_reranked"
                for c in reranked:
                    c.method = method_base
            else:
                # Reranker was requested but UNAVAILABLE -> degrade (honest).
                # Keep dense_bm25/bm25_only results but flag degraded.
                self.degraded = True
                for c in candidates:
                    c.degraded = True
        # if unavailable, candidates stay dense_bm25/bm25_only (degraded handled)

        return candidates[:top_k]

    # ------------------------------------------------------------------ #
    def search(self, query: str, top_k: int = 3, include_paraphrases: bool = True) -> List[FAQHit]:
        """Return ranked FAQ hits with parent answer_text and confidence score."""
        if not self.questions:
            return []

        bm25_s = self._bm25_scores(query)
        emb_s = self._emb_scores(query)

        # Determine available modes.  Phase 1: no fake hash embeddings -- either a
        # real dense model ("transformers") or explicit degraded BM25-only.
        has_bm25 = any(s > 0 for s in bm25_s) or True  # bm25 always available
        has_emb = len(emb_s) > 0
        dense_ok = (self._embedder_kind == "transformers") and has_emb and self.emb_weight > 0
        degraded_bm25_only = (self._embedder_kind == "bm25_only") or self.degraded

        if dense_ok:
            combined = [
                self.bm25_weight * (b / (max(bm25_s) or 1.0))
                + self.emb_weight * (e / (max(emb_s) or 1.0))
                for b, e in zip(bm25_s, emb_s)
            ]
            method = "bm25+emb"
        elif degraded_bm25_only:
            # Explicit degraded mode: pure BM25, flagged degraded, own
            # calibration (below).  Never the old hash-embedding fusion.
            combined = [b / (max(bm25_s) or 1.0) for b in bm25_s]
            method = "bm25-only"
        else:
            combined = [b / (max(bm25_s) or 1.0) for b in bm25_s]
            method = "bm25-only"

        # Absolute BM25 scale for calibration.  BM25 scores are raw IDF-weighted
        # sums; a well-matched FAQ row yields scores in the ~5-20 range for
        # multi-token queries, while an out-of-domain query tops out near ~3.
        # We map the absolute best BM25 to a calibrated confidence.
        max_bm25_abs = max(bm25_s) if bm25_s else 0.0

        # Removed in Phase 2 (task 5): the query-conditioned tracking bonus
        # (_tracking_bonus_at) was a heuristic crutch.  The router now handles
        # tracking disambiguation via its own intent-coverage logic, and the
        # hybrid path (search_hybrid) does its own ranking.  Here we rank on
        # plain BM25 (no bonus) so retrieval stays a clean lexical signal.
        bm25_adj = list(bm25_s)
        max_bm25_abs = max(bm25_adj) if bm25_adj else 0.0

        # Build ranked list
        order = sorted(range(len(self.questions)), key=lambda i: combined[i], reverse=True)
        hits: List[FAQHit] = []
        for i in order[: max(top_k, 0)]:
            if not include_paraphrases and self.is_paraphrases[i]:
                continue
            # Skip empty-answer utterances that have no parent
            if not self.answers[i] and not self.intent_questions[i]:
                continue

            # Confidence: calibrated to absolute BM25 (not per-query-max).
            # Dense (transformers) uses cosine (absolute, ~[0,1]); the degraded
            # bm25_only mode uses its OWN sigmoid center/slope (separate from
            # any dense tuning) so its threshold is independently calibratable.
            if dense_ok and emb_s:
                raw_emb = emb_s[i] / (max(emb_s) or 1.0)
                raw_bm25 = bm25_s[i] / (max_bm25_abs or 1.0) if max_bm25_abs else 0.0
                conf = 0.5 * raw_bm25 + 0.5 * max(0.0, raw_emb)
            else:
                # Absolute BM25 -> calibrated confidence via saturating map.
                # Degraded bm25_only uses its dedicated center/slope; dense-less
                # fallback uses the same dedicated params (no hash cap anymore).
                abs_bm25 = bm25_adj[i]
                center = self.bm25_only_calibration_center
                slope = self.bm25_only_calibration_slope
                conf = 1.0 / (1.0 + math.exp(-(abs_bm25 - center) / slope))
                if degraded_bm25_only:
                    conf = min(conf, self.bm25_only_conf_cap)
            hits.append(
                FAQHit(
                    query=query,
                    intent_id=self.intent_ids[i],
                    intent_question=self.intent_questions[i],
                    answer_text=self.answers[i],
                    agent_name=self.agent_names[i],
                    score=conf,
                    method=method,
                    is_paraphrase=self.is_paraphrases[i],
                    utterance_text=self.questions[i],
                    degraded=bool(degraded_bm25_only),
                )
            )
        return hits


def _gpu_available() -> bool:
    """Return True if torch CUDA is available."""
    try:
        import torch  # type: ignore

        return torch.cuda.is_available()
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# KB lookup (SQL + RapidFuzz), filtered by insurance_type
# --------------------------------------------------------------------------- #

@dataclass
class KBHit:
    """A retrieval result from the deterministic KB path."""

    query: str
    insurance_type: Optional[str]
    search_method: Optional[str]
    codes: Optional[str]
    rahnama: Optional[str]
    glossary_matches: List[str] = field(default_factory=list)
    fuzzy_score: float = 0.0
    id: Optional[int] = None
    # Provenance of the query variant that produced this hit: 'original' (most
    # specific, preferred for answering), 'expanded' (aliases appended to the
    # original), or 'alias_only' (broad Latin-only - least trustworthy for
    # answering; should escalate when the original had no confident match).
    variant: str = "original"


# Insurance value meaning "both/all insurances" -> acts as a wildcard
# when a specific insurance_type is requested (coverage for both applies to
# either).  This is a domain rule, not a guess about individual rows.
_BOTH_INSURANCES = {"هردو بیمه", "همه", "all"}


def _insurance_filter_sql(insurance_type: Optional[str]) -> Tuple[str, List[Any]]:
    """Return a (sql_fragment, params) for the insurance filter.

    When ``insurance_type`` is None/empty -> no filter (wildcard).
    When it is a specific insurance -> match that exact value OR the
    "both insurances" value (``هردو بیمه``) so dual-coverage rows are
    surfaced for either insurer.
    """
    if not insurance_type:
        return "1=1", []
    # Specific insurer: exact match OR the both-insurances wildcard row.
    return (
        "(insurance_type = ? OR insurance_type = ?)",
        [insurance_type, "هردو بیمه"],
    )


def kb_lookup(
    db_path: str,
    query: str,
    insurance_type: Optional[str] = None,
    fuzzy_threshold: int = 75,
    max_results: int = 5,
) -> List[KBHit]:
    """Deterministic SQL + RapidFuzzy lookup over kb_entries.

    Filters by ``insurance_type`` when provided.  Returns rows whose
    ``search_method``, ``codes``, or ``rahnama`` fuzzy-match the query above
    ``fuzzy_threshold``, plus glossary terms that fuzzy-match.

    Note: a ``هردو بیمه`` (both-insurances) row also matches a specific
    insurer filter (dual coverage).
    """
    if not os.path.exists(db_path):
        return []

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # Build the filter (treats 'هردو بیمه' as a wildcard for specific insurers)
    where_clause, params = _insurance_filter_sql(insurance_type)
    cur.execute(f"SELECT * FROM kb_entries WHERE {where_clause}", params)
    rows = cur.fetchall()

    # Glossary matches (term search)
    gloss_matches: List[str] = []
    cur.execute("SELECT term FROM glossary_terms")
    for g in cur.fetchall():
        term = g["term"] or ""
        if _fuzzy_matches(term, query, fuzzy_threshold):
            gloss_matches.append(term)

    hits: List[KBHit] = []
    for r in rows:
        search_method = r["search_method"]
        codes = r["codes"]
        rahnama = r["rahnama"]
        # Score against search_method, codes, and rahnama
        best = 0.0
        if search_method:
            best = max(best, _fuzzy_score(search_method, query))
        if codes:
            # Codes are numeric-ish; use a lenient threshold
            best = max(best, _fuzzy_score(str(codes), query))
        if rahnama:
            best = max(best, _fuzzy_score(rahnama, query))
        # STRICT specificity boost: reward candidates whose INSTRUCTION text
        # (search_method/codes) shares the query's distinctive terms (e.g.
        # کمر/lumbar, نوورپید/novorapid).  Applied to search_method and codes
        # ONLY -- NOT rahnama/guide, which is explanatory and may mention
        # related terms (e.g. id=2 guide mentions کمر but it's a ringer).
        spec = _specificity_score(query, search_method or "")
        spec = max(spec, _specificity_score(query, str(codes) or ""))
        if spec > 0:
            best = max(best, min(100.0, best + spec * 0.5))
        if best >= fuzzy_threshold:
            hits.append(
                KBHit(
                    query=query,
                    insurance_type=r["insurance_type"],
                    search_method=search_method,
                    codes=codes,
                    rahnama=rahnama,
                    glossary_matches=[],
                    fuzzy_score=best,
                    id=r["id"],
                    variant="original",
                )
            )

    # Attach glossary matches to any hit whose rahnama/glossary fuzzy-matches
    if gloss_matches:
        for h in hits:
            haystacks = [h.search_method or "", h.codes or "", h.rahnama or ""]
            for g in gloss_matches:
                if any(_fuzzy_matches(g, haystack, fuzzy_threshold) for haystack in haystacks):
                    h.glossary_matches.append(g)

    # Sort by fuzzy score desc, dedupe by id
    hits.sort(key=lambda h: h.fuzzy_score, reverse=True)
    seen = set()
    out: List[KBHit] = []
    for h in hits:
        if h.id in seen:
            continue
        seen.add(h.id)
        out.append(h)
        if len(out) >= max_results:
            break

    conn.close()
    return out


# Boilerplate instruction phrases common in the KB search_method column.
_KB_BOILERPLATE = {
    "لطفا", "در", "قسمت", "تایپ", "تایپ کنید", "کنم", "مشو", "این", "را",
    "به", "شده", "است", "با", "و", "مراجعه", "نمائید", "کنید", "فرمایید",
    "سلامت", "تامین", "مسلح", "هردو", "بیمه", "دکتر", "جان", "محترم",
    "محترمه", "داریم", "اینجا", "روی", "برای", "میشود", "میگردد", "طبق",
    "متن", "زیر", "مراحل", "قرار", "دستور", "بفرمایید", "کن", "اجازه",
    "افزایش", "کاهش", "حالت", "حسابی", "سالم", "پنل", "کاربری",
    "کاربر", "نام", "کد", "ملی", "شماره", "همراه", "تماس", "سامانه",
    "مداریو", "نوشی", "نویسی", "سایت", "وب",
    "لینک", "شما", "تون", "تونو", "خود", "خودتون", "بهتون", "بهمراجعه",
}


def _tokens(text: str) -> List[str]:
    import re as _re
    t = (normalize_persian_text(text) or "").lower()
    # Strip Arabic/Persian question/exclamation marks and punctuation so
    # "کنم؟" becomes "کنم" (they are not content words).
    t = t.replace("\u061f", " ").replace("\u061d", " ").replace("?", " ").replace("!", " ")
    toks = _re.findall(r"[0-9a-zA-Z\u0600-\u06FF]+", t)
    out: List[str] = []
    for x in toks:
        if len(x) < 2 or x in _SPECIFIC_STOP:
            continue
        out.append(x)
        # Split common Persian possessive/verb suffixes off a token so
        # "نسخهام" -> "نسخه", "بگیرم" -> "بگیر" can match KB/FAQ text that
        # uses the bare stem. Only emit the base when it is itself a plausible
        # word (>= 3 chars) to avoid churning short tokens.
        for suf in ("ام", "هام", "ات", "هات", "مان", "همان", "تان", "ش", "م", "ی", "یم", "ین", "ند"):
            if x.endswith(suf) and len(x) - len(suf) >= 3:
                base = x[: -len(suf)]
                if base not in _SPECIFIC_STOP:
                    out.append(base)
                break
    # de-dup preserving order
    seen = set()
    return [x for x in out if not (x in seen or seen.add(x))]


def _fuzzy_matches(text: str, query: str, threshold: int) -> bool:
    return _fuzzy_score(text, query) >= threshold


# Tokens that are too generic to be "distinctive" for specificity.
_SPECIFIC_STOP = _KB_BOILERPLATE | {"ا", "ی", "ان", "می", "شد", "است", "that", "the", "and", "for", "you", "please", "type", "in", "ام", "آر", "آی", "mri", "mra", "ct", "ultrasound", "sonography"}


def _stem_prefix(token: str) -> str:
    """Reduced stem for Persian/English matching: strip a trailing 'ی'/'ه'
    and trailing 's' so کمر matches کمری and lumbar matches lumbrs-ish."""
    t = token
    for suf in ("ی", "ه", "s", "es"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[: -len(suf)]
    return t


def _specificity_score(query: str, text: str) -> float:
    """Return a 0-100 boost for ``text`` based on shared distinctive tokens
    with ``query`` (using stem-prefix matching so کمر matches کمری, etc.).

    Rewards candidates that contain the query's specific anatomical/clinical
    terms.  Generic tokens (ام/آر MRI parts, boilerplate) are excluded so a
    broad keyword match does not beat a more specific entry.  0 when no
    meaningful overlap.
    """
    if not query or not text:
        return 0.0
    qt_raw = _tokens(query)
    tt_raw = _tokens(text)
    if not qt_raw or not tt_raw:
        return 0.0
    # stems of query tokens (excluding generic)
    q_stems = {_stem_prefix(t) for t in qt_raw if _stem_prefix(t) not in _SPECIFIC_STOP and t not in _SPECIFIC_STOP}
    if not q_stems:
        return 0.0
    # candidate stems
    t_stems = {_stem_prefix(t) for t in tt_raw}
    # overlap via stem-prefix: a query stem matches a candidate stem if equal
    # or one starts with the other (and min length sufficient)
    overlap = set()
    for qs in q_stems:
        if qs in t_stems:
            overlap.add(qs)
        else:
            for ts in t_stems:
                if len(qs) >= 3 and len(ts) >= 3 and (qs.startswith(ts) or ts.startswith(qs)):
                    overlap.add(qs)
                    break
    if not overlap:
        return 0.0
    coverage = len(overlap) / len(q_stems)
    return round(min(100.0, coverage * 100.0 * min(1.0, len(overlap) / 1.5 + 0.3)), 1)


def _fuzzy_score(text: str, query: str) -> float:
    if not text or not query:
        return 0.0
    if fuzz is None:
        # Pure Python fallback: token overlap ratio
        a = set(tokenize(text))
        b = set(tokenize(query))
        if not a or not b:
            return 0.0
        return 100.0 * len(a & b) / len(a | b)
    # Normalise for robust fuzzy matching (case-insensitive, Persian-normalized)
    norm_text = (normalize_persian_text(text) or "").strip().lower()
    norm_q = (normalize_persian_text(query) or "").strip().lower()
    score = fuzz.token_set_ratio(norm_text, norm_q)
    # Also try partial ratio for short codes
    if len(norm_q) <= 12:
        score = max(score, fuzz.partial_ratio(norm_text, norm_q))
    return score


# --------------------------------------------------------------------------- #
# CLI smoke test
# --------------------------------------------------------------------------- #

def _smoke_test(db_path: str, embedding_model: str) -> int:
    """Run a CLI smoke test covering Persian/English drug queries and FAQ routing."""
    print("=" * 70)
    print("Medario RAG - smoke test")
    print("=" * 70)

    failures = 0

    # ---- KB path: drug queries ----
    print("\n[1] KB lookups (SQL + RapidFuzz, insurance_type filtered)")
    # These queries are chosen to match rows that genuinely exist under the
    # given insurance_type, so a 0-hit result is a real failure.
    kb_queries = [
        ("Sodium chloride", "هردو بیمه"),          # many sodium chloride rows
        ("mri lumbar", "بیمه سلامت"),              # id=61
        ("سونوگرافی", "هردو بیمه"),                 # Persian sonography rows
        ("dextrose", "هردو بیمه"),                  # dextrose rows exist
    ]
    for q, ins in kb_queries:
        hits = kb_lookup(db_path, q, insurance_type=ins)
        print(f"\n  query={q!r} insurance_type={ins!r} -> {len(hits)} hit(s)")
        for h in hits[:2]:
            print(f"    id={h.id} fuzzy={h.fuzzy_score:.1f} search_method={h.search_method[:60]!r} codes={h.codes!r}")
        if not hits:
            print(f"    FAIL: expected KB hits for {q!r} under {ins!r}")
            failures += 1

    # ---- FAQ path: hybrid retriever ----
    print("\n[2] FAQ hybrid retriever (BM25 + embeddings)")
    try:
        retriever = FAQHybridRetriever(db_path, embedding_model=embedding_model)
        print(f"  embeddings backend: {retriever._embedder_kind} (model={embedding_model})")
    except Exception as e:
        print(f"  FAILED to init FAQ retriever: {e}")
        failures += 1
        retriever = None

    if retriever is not None:
        faq_queries = [
            ("رمز عبور بیمه سلامت را فراموش کردم", None),
            ("how do I reset my password for insurance health", None),
            ("شماره تماس پشتیبانی تامین اجتماعی", None),
            ("كد مركز نیروهاي مسلح", None),
        ]
        for q, _ in faq_queries:
            hits = retriever.search(q, top_k=2)
            print(f"\n  FAQ query={q[:60]!r} -> {len(hits)} hit(s)")
            for h in hits[:2]:
                print(
                    f"    intent={h.intent_id} paraphrase={h.is_paraphrase} "
                    f"score={h.score:.3f} method={h.method}"
                )
                print(f"      parent_q={h.intent_question[:60]!r}")
                print(f"      agent={h.agent_name!r}")

    # ---- routing summary ----
    print("\n[3] Routing summary")
    print("  drug/codes queries -> kb_lookup (SQL + RapidFuzz)")
    print("  natural-language FAQ queries -> FAQHybridRetriever (BM25 + emb)")

    print("\n" + "=" * 70)
    if failures:
        print(f"SMOKE TEST: {failures} failure(s)")
        return 1
    print("SMOKE TEST: PASSED")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Medario RAG retriever + smoke test")
    parser.add_argument("--db", default="data/processed/kb.sqlite", help="Path to kb.sqlite")
    parser.add_argument("--smoke-test", action="store_true", help="Run CLI smoke test")
    parser.add_argument("--kb-query", default=None, help="KB lookup query string")
    parser.add_argument("--insurance-type", default=None, help="Filter KB lookup by insurance_type")
    parser.add_argument("--faq-query", default=None, help="FAQ hybrid retrieval query string")
    parser.add_argument("--top-k", type=int, default=3, help="Max results for FAQ lookup")
    parser.add_argument(
        "--embedding-model",
        default="BAAI/bge-m3",
        help="Embedding model name (default BAAI/bge-m3)",
    )
    args = parser.parse_args(argv)

    if args.smoke_test:
        return _smoke_test(args.db, args.embedding_model)

    if args.kb_query:
        hits = kb_lookup(args.db, args.kb_query, insurance_type=args.insurance_type)
        print(f"KB lookup: {len(hits)} hit(s) for {args.kb_query!r} (insurance_type={args.insurance_type!r})")
        for h in hits:
            print(f"  id={h.id} fuzzy={h.fuzzy_score:.1f} insurance_type={h.insurance_type!r}")
            print(f"    search_method={h.search_method!r}")
            print(f"    codes={h.codes!r}")
            print(f"    rahnama={h.rahnama!r}")
            if h.glossary_matches:
                print(f"    glossary_matches={h.glossary_matches}")
        return 0

    if args.faq_query:
        retriever = FAQHybridRetriever(args.db, embedding_model=args.embedding_model)
        hits = retriever.search(args.faq_query, top_k=args.top_k)
        print(f"FAQ hybrid: {len(hits)} hit(s) for {args.faq_query!r}")
        for h in hits:
            print(f"  intent={h.intent_id} paraphrase={h.is_paraphrase} score={h.score:.3f} method={h.method}")
            print(f"    answer_text={h.answer_text[:200]!r}")
        return 0

    # No specific query: print usage and exit non-zero
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())