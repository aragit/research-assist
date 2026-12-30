"""Phase 1 tests: vector store backend, glossary-free item text, bm25-only degraded mode."""

from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.vector_store import (  # noqa: E402
    VectorStore,
    _deterministic_embed,
    item_vector_text,
)
from src.rag.retriever import FAQHybridRetriever, _resolve_embedding_mode  # noqa: E402


def _norm(v, dim):
    v = list(v)[:dim]
    v = v + [0.0] * (dim - len(v))
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _temp_db(tmp_path):
    return str(tmp_path / "vec.sqlite")


def test_item_vector_text_excludes_glossary():
    # rahnama/glossary must NOT be part of item vector text
    text = item_vector_text("تایپ کنید novorapid", "800200 s")
    assert "novorapid" in text and "800200" in text
    # explicitly pass a rahnama-like arg? signature takes (search_method, codes);
    # ensure glossary/rahnama are not injected:
    assert "rahnama" not in text.lower()
    assert "glossary" not in text.lower()


def test_vector_store_upsert_search_update_delete():
    dim = 64
    with tempfile.TemporaryDirectory() as d:
        vs = VectorStore(os.path.join(d, "v.sqlite"), dim=dim, ns="faq")
        q = _norm(_deterministic_embed("کد پیگیری نسخه"), dim)
        vs.upsert("a", q, {"intent_id": 27})
        vs.upsert("b", _norm(_deterministic_embed("شناسه سیام"), dim), {"intent_id": 15})
        hits = vs.search(q, k=2)
        assert hits[0].id == "a"
        # update in place
        vs.upsert("a", _norm(_deterministic_embed(" completely unrelated text "), dim), {"intent_id": 99})
        hits2 = vs.search(q, k=10)
        ids = {h.id for h in hits2}
        assert "a" in ids and "b" in ids  # still present, score may reorder
        # delete
        vs.delete("b")
        ids2 = {h.id for h in vs.search(q, k=10)}
        assert "b" not in ids2
        vs.close()


def test_vector_store_atomic_rebuild():
    dim = 32
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "v.sqlite")
        vs = VectorStore(db, dim=dim, ns="items")
        q = _norm(_deterministic_embed("query"), dim)
        vs.rebuild([
            ("x", q, {"src": "1"}),
            ("y", _norm(_deterministic_embed("other"), dim), {"src": "2"}),
        ])
        ids = {h.id for h in vs.search(q, k=10)}
        assert ids == {"x", "y"}
        # rebuild replaces atomically
        vs.rebuild([("z", q, {"src": "3"})])
        ids2 = {h.id for h in vs.search(q, k=10)}
        assert ids2 == {"z"}
        vs.close()


def test_vector_store_persists_across_reopen():
    dim = 48
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "v.sqlite")
        vs = VectorStore(db, dim=dim, ns="faq")
        q = _norm(_deterministic_embed("persist me"), dim)
        vs.upsert("keep", q, {"intent_id": 27})
        vs.close()
        vs2 = VectorStore(db, dim=dim, ns="faq")
        hits = vs2.search(q, k=1)
        assert hits and hits[0].id == "keep"
        vs2.close()


def test_resolve_embedding_mode_degraded():
    # No sentence-transformers in this env -> bm25_only + degraded True
    emb, kind, degraded = _resolve_embedding_mode("BAAI/bge-m3")
    assert kind == "bm25_only"
    assert degraded is True
    assert emb is None


def test_faq_retriever_degraded_flag():
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "kb.sqlite")
        import shutil
        shutil.copyfile(ROOT / "data" / "processed" / "kb.sqlite", db)
        r = FAQHybridRetriever(db)
        assert r.degraded is True
        assert r._embedder_kind == "bm25_only"
        hits = r.search("کد پیگیری نسخه", top_k=3)
        assert all(h.degraded for h in hits)
        assert all(h.method == "bm25-only" for h in hits)


def test_bm25_only_separation_from_dense():
    # degraded retrieval must not claim 'bm25+emb' or hash method
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "kb.sqlite")
        import shutil
        shutil.copyfile(ROOT / "data" / "processed" / "kb.sqlite", db)
        r = FAQHybridRetriever(db)
        hits = r.search("شناسه سیام", top_k=1)
        assert hits[0].method == "bm25-only"
        assert "hash" not in hits[0].method
        assert "emb" not in hits[0].method


def test_bench_script_imports_and_has_components():
    """The bench harness must import and expose the benchmark components
    (dense models, backend compare, reranker, gating policy) even when the
    heavy models/runtimes are unavailable in the current environment."""
    import importlib.util

    p = ROOT / "scripts" / "bench_retrieval.py"
    spec = importlib.util.spec_from_file_location("bench_retrieval", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert hasattr(m, "backend_compare")
    assert hasattr(m, "run_embedding_benchmark")
    assert hasattr(m, "measure_reranker_latency")
    assert hasattr(m, "recommended_gating_policy")
    policy = m.recommended_gating_policy()
    assert policy["vector_store"]["chosen"] in ("sqlite-vec", "faiss")


def test_bench_backend_compare_runs():
    """End-to-end: backend_compare produces real faiss vs sqlite-vec numbers
    using the deterministic embedding (honestly labelled)."""
    import importlib.util

    p = ROOT / "scripts" / "bench_retrieval.py"
    spec = importlib.util.spec_from_file_location("bench_retrieval2", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    # a couple of golden queries with gold intents
    qs = [
        ("کد پیگیری نسخهام رو چطور بگیرم", "همه", 27),
        ("شناسه سیام چیه", "همه", 15),
    ]
    res = m.backend_compare(qs, k=5)
    backends = {r["backend"]: r for r in res}
    assert any("faiss" in b for b in backends)
    assert any("sqlite-vec" in b for b in backends)
    for r in res:
        assert r["recall_at_k"] is not None
        assert r["search_p50_ms"] >= 0