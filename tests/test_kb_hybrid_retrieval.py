"""FTS5 BM25, Reciprocal Rank Fusion, metadata filters, and citations."""

from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.professional.kb.fts import build_fts_match, lexical_tokens, search_bm25
from proagent_os.professional.kb.retrieve import rrf_fuse
from proagent_os.professional.tools.base import ToolContext
from proagent_os.professional.tools.builtins import KbSearchTool
from proagent_os.services import get_services


def _tenant(name: str = "KB Co") -> str:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": name,
            "api_key": new_id("pk"),
            "goals": "",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
        },
    )
    return tid


def _use(monkeypatch: pytest.MonkeyPatch, **env: str) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()


def test_fts_match_quotes_operators_and_punctuation():
    match = build_fts_match('foo-bar:baz" AND * OR NOT')
    assert match is not None
    assert '"and"' in match  # quoted literal token, not an FTS operator
    assert match.startswith('"')
    # Raw punctuation-only queries have no tokens.
    assert build_fts_match('*** ::: """') is None
    tokens = lexical_tokens("知识库 retrieval")
    assert "retrieval" in tokens
    assert "知" in tokens
    assert "知识" in tokens


def test_fts5_bm25_rare_term_and_exact_recall(monkeypatch):
    _use(monkeypatch, PROAGENT_KB_RETRIEVAL_MODE="bm25")
    tid = _tenant()
    kb = get_services().kb
    kb.ingest_text(tid, "manual", "Rare", "the xylophone_qzx protocol is documented here")
    kb.ingest_text(tid, "manual", "Common", "general notes about conversion rate targets")
    kb.ingest_text(tid, "manual", "Exact", "alpha beta gamma")
    rare = kb.search(tid, "xylophone_qzx", top_k=3)
    assert rare
    assert rare[0]["title"] == "Rare"
    assert "xylophone_qzx" in rare[0]["content"]
    exact = kb.search(tid, "alpha beta", top_k=3)
    assert exact[0]["content"] == "alpha beta gamma"
    assert exact[0]["retrieval_methods"] == ["bm25"]
    fts_rows = get_db().fetchone("SELECT COUNT(*) AS n FROM kb_chunks_fts")
    assert fts_rows["n"] >= 3


def test_cjk_and_punctuation_queries_do_not_raise(monkeypatch):
    _use(monkeypatch, PROAGENT_KB_RETRIEVAL_MODE="bm25")
    tid = _tenant()
    kb = get_services().kb
    kb.ingest_text(tid, "manual", "CJK", "知识库检索支持中文查询和混合排序")
    kb.ingest_text(tid, "manual", "Latin", "punctuation should never break MATCH")
    hits = kb.search(tid, "知识", top_k=3)
    assert hits
    assert hits[0]["title"] == "CJK"
    for query in (
        'foo-bar:baz"',
        "AND OR NOT",
        "alpha*beta",
        "((unbalanced)",
        "NEAR(foo bar)",
        "知识:库-检索",
        '"unclosed',
        "-",
        ":",
    ):
        result = kb.search(tid, query, top_k=3)
        assert isinstance(result, list)


def test_malformed_match_falls_back_without_operational_error(monkeypatch):
    tid = _tenant()
    kb = get_services().kb
    kb.ingest_text(tid, "manual", "Doc", "safe fallback content about widgets")
    with get_db().connect() as conn:
        # Bypass sanitizer to prove search_bm25 swallows FTS syntax errors.
        try:
            conn.execute(
                "SELECT chunk_id FROM kb_chunks_fts WHERE kb_chunks_fts MATCH ?",
                ("foo-bar:baz",),
            )
            raised = False
        except sqlite3.OperationalError:
            raised = True
        assert raised
        hits = search_bm25(conn, tid, "foo-bar:baz", limit=5)
        assert hits is not None


def test_python_bm25_fallback_when_fts_missing(monkeypatch):
    _use(monkeypatch, PROAGENT_KB_RETRIEVAL_MODE="bm25")
    tid = _tenant()
    kb = get_services().kb
    kb.ingest_text(tid, "manual", "Widgets", "widget inventory and spare parts")
    monkeypatch.setattr(
        "proagent_os.professional.kb.store.search_bm25",
        lambda *args, **kwargs: None,
    )
    hits = kb.search(tid, "widget inventory", top_k=3)
    assert hits
    assert hits[0]["title"] == "Widgets"
    assert hits[0]["retrieval_methods"] == ["bm25"]


def test_rrf_fusion_outranks_single_signal_miss():
    # B is rank 2 in both lists; A is BM25-only rank 1. With k=60, B wins.
    fused = rrf_fuse(
        [
            ("bm25", ["A", "B", "C"]),
            ("vector", ["C", "B", "D"]),
        ],
        k=60,
    )
    order = [chunk_id for chunk_id, _score, _methods in fused]
    assert order[0] in {"B", "C"}
    scores = {chunk_id: score for chunk_id, score, _methods in fused}
    assert scores["B"] > scores["A"]
    methods = {chunk_id: meth for chunk_id, _score, meth in fused}
    assert methods["B"] == ["bm25", "vector"]
    assert methods["A"] == ["bm25"]
    assert methods["D"] == ["vector"]


def test_hybrid_rrf_includes_chunk_missed_by_one_retriever(monkeypatch):
    _use(monkeypatch, PROAGENT_KB_RETRIEVAL_MODE="hybrid")
    tid = _tenant()
    kb = get_services().kb
    kb.ingest_text(tid, "manual", "Lexical", "rareterm_zzq rareterm_zzq filler words")
    kb.ingest_text(tid, "manual", "Exact", "alpha beta")
    kb.ingest_text(tid, "manual", "Other", "zzzz unrelated weather")

    def fake_vector(self, tenant_id, query, chunks, top_k):
        # Pretend the vector retriever missed the lexical rare-term chunk.
        ranked = []
        for chunk in chunks:
            if chunk["title"] == "Exact":
                ranked.append((chunk, 0.99))
            elif chunk["title"] == "Other":
                ranked.append((chunk, 0.10))
        return ranked[:top_k]

    monkeypatch.setattr(
        "proagent_os.professional.kb.store.KnowledgeBase._rank_vector_new",
        fake_vector,
    )
    hits = kb.search(tid, "rareterm_zzq alpha beta", top_k=3, mode="hybrid")
    titles = [hit["title"] for hit in hits]
    assert "Lexical" in titles
    lexical = next(hit for hit in hits if hit["title"] == "Lexical")
    assert "bm25" in lexical["retrieval_methods"]
    exact = next(hit for hit in hits if hit["title"] == "Exact")
    assert "vector" in exact["retrieval_methods"]


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_mode_selection_env_and_per_query(monkeypatch, mode):
    _use(monkeypatch, PROAGENT_KB_RETRIEVAL_MODE=mode)
    tid = _tenant()
    kb = get_services().kb
    kb.ingest_text(tid, "manual", "Exact", "alpha beta")
    kb.ingest_text(tid, "manual", "Repeated", "alpha alpha alpha beta")
    hits = kb.search(tid, "alpha beta", top_k=2)
    assert hits
    if mode == "bm25":
        assert hits[0]["retrieval_methods"] == ["bm25"]
    elif mode == "vector":
        assert hits[0]["retrieval_methods"] == ["vector"]
    else:
        assert set(hits[0]["retrieval_methods"]) <= {"bm25", "vector"}
        assert hits[0]["retrieval_methods"]
    override = kb.search(tid, "alpha beta", top_k=2, mode="bm25")
    assert override[0]["retrieval_methods"] == ["bm25"]


def test_cross_tenant_isolation_all_modes(monkeypatch):
    tenant_a = _tenant("A")
    tenant_b = _tenant("B")
    kb = get_services().kb
    kb.ingest_text(tenant_a, "manual", "SecretA", "tenant-a-only token qzxalpha")
    kb.ingest_text(tenant_b, "manual", "SecretB", "tenant-b-only token qzxalpha")
    for mode in ("bm25", "vector", "hybrid"):
        _use(monkeypatch, PROAGENT_KB_RETRIEVAL_MODE=mode)
        # Vector/hybrid ingest after the mode switch so embeddings exist.
        if mode != "bm25":
            kb.reindex_embeddings(tenant_a)
            kb.reindex_embeddings(tenant_b)
        hits_a = kb.search(tenant_a, "qzxalpha", top_k=5, mode=mode)
        hits_b = kb.search(tenant_b, "qzxalpha", top_k=5, mode=mode)
        assert hits_a and all(hit["title"] == "SecretA" for hit in hits_a)
        assert hits_b and all(hit["title"] == "SecretB" for hit in hits_b)
        assert all(hit["source"] == "manual" for hit in hits_a + hits_b)


def test_metadata_filters_source_tags_and_custom(monkeypatch):
    _use(monkeypatch, PROAGENT_KB_RETRIEVAL_MODE="bm25")
    tid = _tenant()
    kb = get_services().kb
    kb.ingest_text(
        tid,
        "runbook",
        "API",
        "elevated 5xx error rate playbook",
        metadata={"team": "sre", "severity": "high"},
        tags=["ops", "oncall"],
    )
    kb.ingest_text(
        tid,
        "handbook",
        "HR",
        "elevated 5xx error rate is not an hr topic but shares words",
        metadata={"team": "people", "severity": "low"},
        tags=["hr"],
    )
    by_source = kb.search(tid, "elevated 5xx", top_k=5, filters={"source": "runbook"})
    assert by_source and all(hit["source"] == "runbook" for hit in by_source)
    by_tags = kb.search(tid, "elevated 5xx", top_k=5, filters={"tags": ["ops"]})
    assert by_tags and all(hit["title"] == "API" for hit in by_tags)
    by_meta = kb.search(tid, "elevated 5xx", top_k=5, filters={"team": "sre"})
    assert by_meta and all(hit["title"] == "API" for hit in by_meta)
    none = kb.search(tid, "elevated 5xx", top_k=5, filters={"team": "finance"})
    assert none == []


def test_delete_and_update_keep_fts_in_sync(monkeypatch):
    _use(monkeypatch, PROAGENT_KB_RETRIEVAL_MODE="bm25")
    tid = _tenant()
    kb = get_services().kb
    meta = kb.ingest_text(tid, "manual", "Orig", "original uniquephrase_abc content")
    doc_id = meta["document_id"]
    hits = kb.search(tid, "uniquephrase_abc", top_k=3)
    assert hits and hits[0]["doc_id"] == doc_id
    kb.update_document(tid, doc_id, content="replacement uniquephrase_xyz content")
    assert kb.search(tid, "uniquephrase_abc", top_k=3) == []
    updated = kb.search(tid, "uniquephrase_xyz", top_k=3)
    assert updated and updated[0]["doc_id"] == doc_id
    fts_after_update = get_db().fetchall(
        "SELECT body FROM kb_chunks_fts WHERE document_id=?",
        (doc_id,),
    )
    assert fts_after_update
    assert all("uniquephrase_abc" not in (row["body"] or "") for row in fts_after_update)
    assert kb.delete_document(tid, doc_id) is True
    assert kb.search(tid, "uniquephrase_xyz", top_k=3) == []
    leftover = get_db().fetchone(
        "SELECT COUNT(*) AS n FROM kb_chunks_fts WHERE document_id=?",
        (doc_id,),
    )
    assert leftover["n"] == 0
    assert kb.delete_document(tid, doc_id) is False


def test_structured_citations_preserve_legacy_fields(monkeypatch):
    _use(monkeypatch, PROAGENT_KB_RETRIEVAL_MODE="hybrid")
    tid = _tenant()
    kb = get_services().kb
    kb.ingest_text(tid, "wiki", "Guide", "conversion rate target is 2.5 percent")
    hits = kb.search(tid, "conversion rate", top_k=1)
    hit = hits[0]
    for key in (
        "chunk_id",
        "document_id",
        "title",
        "source",
        "chunk_index",
        "score",
        "content",
        "doc_id",
        "snippet",
        "retrieval_methods",
    ):
        assert key in hit
    assert hit["doc_id"] == hit["document_id"]
    assert hit["source"] == "wiki"
    assert hit["snippet"]
    assert isinstance(hit["retrieval_methods"], list)


@pytest.mark.asyncio
async def test_kb_search_tool_and_api_integration(monkeypatch):
    _use(monkeypatch, PROAGENT_KB_RETRIEVAL_MODE="bm25")
    from proagent_os.main import create_app

    with TestClient(create_app()) as client:
        created = client.post(
            "/api/v1/tenants",
            headers={"Authorization": "Bearer test-admin-key"},
            json={"name": "Hybrid Co", "tone": "concise"},
        )
        assert created.status_code == 200, created.text
        tenant_id = created.json()["id"]
        token = {"Authorization": f"Bearer {created.json()['api_key']}"}
        ingested = client.post(
            "/api/v1/kb/ingest/text",
            headers=token,
            json={
                "title": "Runbook",
                "content": "page on-call when api 5xx exceeds budget",
                "source": "ops",
                "tags": ["oncall"],
                "metadata": {"team": "sre"},
            },
        )
        assert ingested.status_code == 200, ingested.text
        client.post(
            "/api/v1/kb/ingest/text",
            headers=token,
            json={
                "title": "Handbook",
                "content": "page layout uses a 5xx dummy class in css",
                "source": "design",
                "tags": ["ui"],
            },
        )
        found = client.post(
            "/api/v1/kb/search",
            headers=token,
            json={
                "query": "page on-call 5xx",
                "top_k": 3,
                "mode": "bm25",
                "filters": {"source": "ops", "tags": ["oncall"]},
            },
        )
        assert found.status_code == 200, found.text
        hits = found.json()["hits"]
        assert hits
        assert hits[0]["source"] == "ops"
        assert hits[0]["doc_id"]
        assert hits[0]["retrieval_methods"] == ["bm25"]
        bad = client.post(
            "/api/v1/kb/search",
            headers=token,
            json={"query": 'foo-bar:"baz', "top_k": 2, "mode": "hybrid"},
        )
        assert bad.status_code == 200, bad.text

    tool = KbSearchTool()
    result = await tool.run(
        {
            "query": "page on-call",
            "top_k": 2,
            "mode": "bm25",
            "filters": '{"source":"ops"}',
        },
        ToolContext(tenant_id=tenant_id),
    )
    assert result.ok
    assert result.output["hits"]
    assert result.output["hits"][0]["source"] == "ops"


def test_migration_backfills_existing_chunks():
    tid = _tenant()
    kb = get_services().kb
    kb.ingest_text(tid, "manual", "Backfill", "backfill token mnopqr")
    db = get_db()
    db.execute("DELETE FROM kb_chunks_fts")
    assert db.fetchone("SELECT COUNT(*) AS n FROM kb_chunks_fts")["n"] == 0
    from proagent_os.professional.kb.fts import backfill_chunks

    with db.connect() as conn:
        written = backfill_chunks(conn)
    assert written >= 1
    _use_mode_search = kb.search(tid, "mnopqr", top_k=1, mode="bm25")
    assert _use_mode_search
    assert _use_mode_search[0]["title"] == "Backfill"


def test_update_document_keeps_old_chunks_when_embedder_fails(monkeypatch):
    _use(monkeypatch, PROAGENT_KB_RETRIEVAL_MODE="hybrid")
    tid = _tenant()
    kb = get_services().kb
    meta = kb.ingest_text(tid, "manual", "Keep", "original uniquephrase_keep content")
    doc_id = meta["document_id"]
    before_chunks = get_db().fetchall(
        "SELECT id, content FROM kb_chunks WHERE document_id=?",
        (doc_id,),
    )
    before_fts = get_db().fetchall(
        "SELECT chunk_id, body FROM kb_chunks_fts WHERE document_id=?",
        (doc_id,),
    )
    assert before_chunks and before_fts
    assert kb.search(tid, "uniquephrase_keep", top_k=3)

    fail = {"on": True}

    class BoomEmbedder:
        model = "stub"
        dims = 64

        def embed_texts(self, texts):
            from proagent_os.professional.kb.embeddings import EmbeddingsError, StubEmbedder

            if fail["on"]:
                raise EmbeddingsError("transient embeddings failure")
            return StubEmbedder(dims=64).embed_texts(texts)

    monkeypatch.setattr(
        "proagent_os.professional.kb.store.get_embedder",
        lambda settings=None: BoomEmbedder(),
    )
    from proagent_os.professional.kb.embeddings import EmbeddingsError

    with pytest.raises(EmbeddingsError, match="transient"):
        kb.update_document(tid, doc_id, content="replacement uniquephrase_lost content")

    fail["on"] = False

    after_chunks = get_db().fetchall(
        "SELECT id, content FROM kb_chunks WHERE document_id=?",
        (doc_id,),
    )
    after_fts = get_db().fetchall(
        "SELECT chunk_id, body FROM kb_chunks_fts WHERE document_id=?",
        (doc_id,),
    )
    assert [row["id"] for row in after_chunks] == [row["id"] for row in before_chunks]
    assert [row["content"] for row in after_chunks] == [row["content"] for row in before_chunks]
    assert [row["chunk_id"] for row in after_fts] == [row["chunk_id"] for row in before_fts]
    hits = kb.search(tid, "uniquephrase_keep", top_k=3)
    assert hits and hits[0]["doc_id"] == doc_id
    assert kb.search(tid, "uniquephrase_lost", top_k=3) == []
    stored = get_db().fetchone("SELECT content FROM kb_documents WHERE id=?", (doc_id,))
    assert "uniquephrase_keep" in stored["content"]


def test_retrieval_mode_from_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv("PROAGENT_KB_RETRIEVAL_MODE", raising=False)
    (tmp_path / ".env").write_text("PROAGENT_KB_RETRIEVAL_MODE=hybrid\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    from proagent_os.professional.kb.store import (
        new_stack_mode_from_env,
        process_needs_embeddings,
        resolve_search_mode,
    )

    assert get_settings().kb_retrieval_mode == "hybrid"
    assert new_stack_mode_from_env() == "hybrid"
    mode, use_new_stack = resolve_search_mode()
    assert mode == "hybrid"
    assert use_new_stack is True
    assert process_needs_embeddings() is True


def test_search_bm25_filters_allowed_chunks_before_limit(monkeypatch):
    _use(monkeypatch, PROAGENT_KB_RETRIEVAL_MODE="bm25")
    tid = _tenant()
    kb = get_services().kb
    allowed_ids = []
    for i in range(35):
        meta = kb.ingest_text(
            tid,
            "manual",
            f"Excluded {i}",
            "rankterm_qzx " * 12,
            tags=["skip"],
        )
        del meta
    first = kb.ingest_text(
        tid,
        "manual",
        "Allowed A",
        "rankterm_qzx allowed alpha",
        tags=["keep"],
    )
    second = kb.ingest_text(
        tid,
        "manual",
        "Allowed B",
        "rankterm_qzx allowed beta with extra filler words",
        tags=["keep"],
    )
    rows = get_db().fetchall(
        "SELECT id, document_id FROM kb_chunks WHERE tenant_id=?",
        (tid,),
    )
    allowed_docs = {first["document_id"], second["document_id"]}
    allowed_ids = [row["id"] for row in rows if row["document_id"] in allowed_docs]
    assert len(allowed_ids) == 2

    with get_db().connect() as conn:
        unfiltered = search_bm25(conn, tid, "rankterm_qzx", limit=2)
        filtered = search_bm25(
            conn,
            tid,
            "rankterm_qzx",
            limit=2,
            chunk_ids=allowed_ids,
        )
    assert unfiltered is not None and len(unfiltered) == 2
    assert all(chunk_id not in allowed_ids for chunk_id, _score in unfiltered)
    assert filtered is not None
    assert [chunk_id for chunk_id, _score in filtered] == [
        chunk_id for chunk_id, _score in filtered if chunk_id in allowed_ids
    ]
    assert len(filtered) == 2
    assert set(chunk_id for chunk_id, _score in filtered) == set(allowed_ids)

    hits = kb.search(tid, "rankterm_qzx", top_k=2, filters={"tags": ["keep"]})
    assert len(hits) == 2
    assert {hit["title"] for hit in hits} == {"Allowed A", "Allowed B"}


def test_explicit_bm25_mode_skips_embeddings_despite_legacy_hybrid(monkeypatch):
    _use(
        monkeypatch,
        PROAGENT_KB_RETRIEVAL="hybrid",
        PROAGENT_KB_RETRIEVAL_MODE="bm25",
    )
    from proagent_os.professional.kb.store import process_needs_embeddings

    assert process_needs_embeddings() is False

    def boom(settings=None):
        raise AssertionError("BM25 mode must not construct an embedder")

    monkeypatch.setattr("proagent_os.professional.kb.store.get_embedder", boom)
    tid = _tenant()
    kb = get_services().kb
    meta = kb.ingest_text(tid, "manual", "Offline", "bm25 only uniquephrase_nobed")
    assert meta["chunks"] >= 1
    assert get_db().fetchone("SELECT COUNT(*) AS n FROM kb_chunk_embeddings")["n"] == 0
    hits = kb.search(tid, "uniquephrase_nobed", top_k=1)
    assert hits and hits[0]["title"] == "Offline"
    kb.update_document(tid, meta["document_id"], content="bm25 only uniquephrase_still")
    assert get_db().fetchone("SELECT COUNT(*) AS n FROM kb_chunk_embeddings")["n"] == 0
    assert kb.search(tid, "uniquephrase_still", top_k=1)
