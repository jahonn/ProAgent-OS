from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from proagent_os.config import get_settings
from proagent_os.db import dumps, get_db, loads, new_id, utcnow
from proagent_os.metering import record_usage
from proagent_os.observability import SPAN_KB_SEARCH, span
from proagent_os.professional.kb.chunking import chunk_text
from proagent_os.professional.kb.embeddings import EmbeddingsError, get_embedder
from proagent_os.professional.kb.fts import (
    delete_document as fts_delete_document,
    search_bm25,
    snippet_for,
    upsert_chunk,
)
from proagent_os.professional.kb.ingest import fetch_url_text, read_local_file
from proagent_os.professional.kb.retrieve import (
    pack_embedding,
    rank_chunks,
    rank_chunks_lexical,
    rank_chunks_with_embeddings,
    rank_chunks_with_similarities,
    rrf_fuse,
    unpack_embedding,
)
from proagent_os.professional.kb.vector_store import get_vector_store

_VALID_MODES = {"bm25", "hybrid", "vector"}


def new_stack_mode_from_env() -> Optional[str]:
    """Return the FTS5/RRF mode when ``PROAGENT_KB_RETRIEVAL_MODE`` is set.

    Resolves through ``Settings`` so both process env vars and ``.env`` files
    are honored. ``None`` means the variable is unset and search keeps the
    historical ``PROAGENT_KB_RETRIEVAL`` path.
    """
    raw = get_settings().kb_retrieval_mode
    if raw is None:
        return None
    value = str(raw).strip().lower()
    if not value:
        return None
    if value not in _VALID_MODES:
        raise ValueError(
            "PROAGENT_KB_RETRIEVAL_MODE must be hybrid, bm25, or vector"
        )
    return value


def resolve_search_mode(
    override: Optional[str] = None,
) -> Tuple[str, bool]:
    """Return ``(mode, use_new_stack)``.

    A per-query ``mode`` always selects the FTS5/RRF stack. Otherwise
    ``PROAGENT_KB_RETRIEVAL_MODE`` selects it. When that variable is unset,
    search keeps the historical ``PROAGENT_KB_RETRIEVAL`` path.
    """
    if override is not None and str(override).strip():
        mode = str(override).strip().lower()
        if mode not in _VALID_MODES:
            raise ValueError("mode must be hybrid, bm25, or vector")
        return mode, True
    env_mode = new_stack_mode_from_env()
    if env_mode is not None:
        return env_mode, True
    settings = get_settings()
    return settings.kb_retrieval, False


def process_needs_embeddings() -> bool:
    env_mode = new_stack_mode_from_env()
    if env_mode is not None:
        return env_mode != "bm25"
    settings = get_settings()
    return settings.kb_retrieval != "bm25"


class KnowledgeBase:
    def __init__(self) -> None:
        self.db = get_db()

    def ingest_text(
        self,
        tenant_id: str,
        source: str,
        title: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        chunks = chunk_text(content)
        # Embed before any insert so a failed request leaves the corpus unchanged.
        # BM25 does not construct an embedder, including when the backend is openai.
        vectors = None
        model = ""
        dims = 0
        settings = get_settings()
        if process_needs_embeddings() and chunks:
            embedder = get_embedder()
            # A missing sqlite-vec extension fails here, before any insert and
            # before a remote embeddings call. BM25 does not enter this branch.
            get_vector_store(settings).ensure_available(self.db)
            vectors = embedder.embed_texts(chunks)
            if len(vectors) != len(chunks):
                raise EmbeddingsError(
                    f"embedder returned {len(vectors)} vectors for {len(chunks)} chunks"
                )
            model = embedder.model
            dims = embedder.dims
        doc_id = new_id("doc")
        meta = dict(metadata or {})
        tag_list = _normalize_tags(tags if tags is not None else meta.get("tags"))
        if tag_list and "tags" not in meta:
            meta["tags"] = tag_list
        doc_title = title or source
        self.db.insert(
            "kb_documents",
            {
                "id": doc_id,
                "tenant_id": tenant_id,
                "source": source,
                "title": doc_title,
                "content": content,
                "created_at": utcnow(),
                "metadata_json": dumps(meta),
                "tags_json": dumps(tag_list),
            },
        )
        written: List[Tuple[str, str]] = []
        for i, ch in enumerate(chunks):
            chunk_id = new_id("chk")
            self.db.insert(
                "kb_chunks",
                {
                    "id": chunk_id,
                    "document_id": doc_id,
                    "tenant_id": tenant_id,
                    "chunk_index": i,
                    "content": ch,
                    "tokens_estimate": max(1, len(ch.split())),
                },
            )
            written.append((chunk_id, ch))
            if vectors is not None:
                self._write_embedding(chunk_id, tenant_id, vectors[i], dims=dims, model=model)
        self._index_chunks(tenant_id, doc_id, doc_title, source, written)
        return {"document_id": doc_id, "title": title, "chunks": len(chunks), "source": source}

    async def ingest_url(self, tenant_id: str, url: str) -> Dict[str, Any]:
        title, text = await fetch_url_text(url)
        return self.ingest_text(tenant_id, source=url, title=title, content=text)

    def ingest_file(self, tenant_id: str, path: Path) -> Dict[str, Any]:
        title, text = read_local_file(path)
        return self.ingest_text(tenant_id, source=str(path), title=title, content=text)

    def list_documents(self, tenant_id: str) -> List[Dict[str, Any]]:
        return self.db.fetchall(
            "SELECT id, source, title, created_at, length(content) AS chars FROM kb_documents WHERE tenant_id=? ORDER BY created_at DESC",
            (tenant_id,),
        )

    def update_document(
        self,
        tenant_id: str,
        document_id: str,
        *,
        content: Optional[str] = None,
        title: Optional[str] = None,
        source: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        row = self.db.fetchone(
            "SELECT id, source, title, content, metadata_json, tags_json "
            "FROM kb_documents WHERE id=? AND tenant_id=?",
            (document_id, tenant_id),
        )
        if not row:
            raise KeyError(f"document {document_id} not found")
        new_content = row["content"] if content is None else content
        new_title = row["title"] if title is None else title
        new_source = row["source"] if source is None else source
        meta = loads(row.get("metadata_json") or "{}", {}) or {}
        if metadata is not None:
            meta = dict(metadata)
        tag_list = _normalize_tags(tags if tags is not None else loads(row.get("tags_json") or "[]", []))
        if tags is None and metadata is not None and "tags" in meta:
            tag_list = _normalize_tags(meta.get("tags"))
        if tag_list:
            meta["tags"] = tag_list
        chunks = chunk_text(new_content)
        # Embed before any destructive write so a failed request leaves the
        # previously searchable chunks, embeddings, and FTS rows intact.
        vectors, model, dims = self._embed_chunks(chunks)
        old_chunks = self.db.fetchall(
            "SELECT id FROM kb_chunks WHERE document_id=? AND tenant_id=?",
            (document_id, tenant_id),
        )
        old_ids = [row["id"] for row in old_chunks]
        written: List[Tuple[str, str]] = []
        new_rows: List[Tuple[str, int, str]] = []
        for i, ch in enumerate(chunks):
            chunk_id = new_id("chk")
            written.append((chunk_id, ch))
            new_rows.append((chunk_id, i, ch))
        settings = get_settings()
        store = get_vector_store(settings)
        with self.db.connect() as conn:
            fts_delete_document(conn, tenant_id, document_id)
            for chunk_id in old_ids:
                conn.execute(
                    "DELETE FROM kb_chunk_embeddings WHERE chunk_id=? AND tenant_id=?",
                    (chunk_id, tenant_id),
                )
            conn.execute(
                "DELETE FROM kb_chunks WHERE document_id=? AND tenant_id=?",
                (document_id, tenant_id),
            )
            conn.execute(
                """
                UPDATE kb_documents
                SET source=?, title=?, content=?, metadata_json=?, tags_json=?
                WHERE id=? AND tenant_id=?
                """,
                (
                    new_source,
                    new_title,
                    new_content,
                    dumps(meta),
                    dumps(tag_list),
                    document_id,
                    tenant_id,
                ),
            )
            for i, (chunk_id, _chunk_index, ch) in enumerate(new_rows):
                conn.execute(
                    """
                    INSERT INTO kb_chunks (
                        id, document_id, tenant_id, chunk_index, content, tokens_estimate
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        document_id,
                        tenant_id,
                        _chunk_index,
                        ch,
                        max(1, len(ch.split())),
                    ),
                )
                if vectors is not None and store.kind == "blob":
                    conn.execute(
                        """
                        INSERT INTO kb_chunk_embeddings (
                            chunk_id, tenant_id, dims, embedding, model
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            chunk_id,
                            tenant_id,
                            dims,
                            pack_embedding(vectors[i]),
                            model,
                        ),
                    )
                upsert_chunk(
                    conn,
                    chunk_id=chunk_id,
                    tenant_id=tenant_id,
                    document_id=document_id,
                    content=ch,
                    title=new_title,
                    source=new_source,
                )
        # sqlite-vec rows live outside the blob tables. Drop stale vectors only
        # after replacement embeddings exist and the SQL transaction committed.
        if store.kind != "blob" and old_ids:
            store.delete(self.db, old_ids)
        if vectors is not None and store.kind != "blob":
            for i, (chunk_id, _content) in enumerate(written):
                self._write_embedding(
                    chunk_id, tenant_id, vectors[i], dims=dims, model=model
                )
        return {
            "document_id": document_id,
            "title": new_title,
            "chunks": len(chunks),
            "source": new_source,
        }

    def delete_document(self, tenant_id: str, document_id: str) -> bool:
        row = self.db.fetchone(
            "SELECT id FROM kb_documents WHERE id=? AND tenant_id=?",
            (document_id, tenant_id),
        )
        if not row:
            return False
        self._delete_document_rows(tenant_id, document_id, keep_document=False)
        return True

    def search(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 5,
        *,
        mode: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        settings = get_settings()
        resolved_mode, use_new_stack = resolve_search_mode(mode)
        with span(
            SPAN_KB_SEARCH,
            {
                "tenant_id": tenant_id,
                "kb.retrieval": resolved_mode,
                "kb.top_k": top_k,
            },
        ) as current:
            chunks = self._load_chunks(tenant_id, filters=filters)
            if use_new_stack:
                ranked = self._rank_new_stack(
                    tenant_id,
                    query,
                    chunks,
                    mode=resolved_mode,
                    top_k=top_k,
                    rrf_k=int(settings.kb_rrf_k),
                )
            elif resolved_mode == "bm25":
                ranked = [
                    (chunk, score, ["bm25"])
                    for chunk, score in rank_chunks(query, chunks, top_k=top_k)
                ]
            else:
                pairs, used = self._rank_embedded(
                    tenant_id,
                    query,
                    chunks,
                    top_k=top_k,
                    mode=resolved_mode,
                )
                ranked = [
                    (chunk, score, _legacy_methods(used))
                    for chunk, score in pairs
                ]
            hits = [_hit(c, score, query=query, methods=methods) for c, score, methods in ranked]
            if current is not None:
                current.set_attribute("kb.hits", len(hits))
            record_usage(tenant_id, "kb_search", 1)
            return hits

    def reindex_embeddings(self, tenant_id: Optional[str] = None) -> Dict[str, Any]:
        """Write embeddings for existing chunks. Safe to run more than once."""
        if tenant_id:
            chunks = self.db.fetchall(
                "SELECT id, tenant_id, content FROM kb_chunks WHERE tenant_id=?",
                (tenant_id,),
            )
        else:
            chunks = self.db.fetchall("SELECT id, tenant_id, content FROM kb_chunks")
        embedder = get_embedder()
        get_vector_store().ensure_available(self.db)
        vectors = embedder.embed_texts([ch["content"] for ch in chunks]) if chunks else []
        if len(vectors) != len(chunks):
            raise EmbeddingsError(
                f"embedder returned {len(vectors)} vectors for {len(chunks)} chunks"
            )
        for ch, vec in zip(chunks, vectors, strict=True):
            self._write_embedding(
                ch["id"],
                ch["tenant_id"],
                vec,
                dims=embedder.dims,
                model=embedder.model,
            )
        return {
            "chunks": len(chunks),
            "upserted": len(chunks),
            "dims": embedder.dims,
            "model": embedder.model,
        }

    def _load_chunks(
        self,
        tenant_id: str,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        rows = self.db.fetchall(
            "SELECT c.id, c.content, c.document_id, c.chunk_index, d.title, d.source, "
            "d.metadata_json, d.tags_json "
            "FROM kb_chunks c JOIN kb_documents d ON d.id = c.document_id "
            "WHERE c.tenant_id=? AND d.tenant_id=?",
            (tenant_id, tenant_id),
        )
        if not filters:
            return rows
        return [row for row in rows if _matches_filters(row, filters)]

    def _rank_embedded(
        self,
        tenant_id: str,
        query: str,
        chunks: Sequence[Dict[str, Any]],
        *,
        top_k: int,
        mode: Optional[str] = None,
    ) -> Tuple[List[Tuple[Dict[str, Any], float]], str]:
        """Hybrid or vector rank. Incomplete embeddings fall back to BM25.

        A configured openai backend is resolved first, so a missing key or
        base URL raises instead of searching with the stub. The blob store
        still loads every embedding and scores cosine in Python. Any other
        store (sqlite-vec, or a test double) must already have loaded; a
        missing extension raises and does not fall back to blob cosine.
        """
        embedder = get_embedder()
        if not chunks:
            return [], mode or "bm25"
        settings = get_settings()
        retrieval = mode or settings.kb_retrieval
        store = get_vector_store(settings)
        if store.kind == "blob":
            vectors = self._aligned_vectors(
                tenant_id,
                chunks,
                dims=embedder.dims,
                model=embedder.model,
            )
            if vectors is None:
                return rank_chunks(query, chunks, top_k=top_k), "bm25"
            query_vec = embedder.embed_texts([query])[0]
            return (
                rank_chunks_with_embeddings(
                    query,
                    chunks,
                    vectors,
                    mode=retrieval,
                    alpha=float(settings.kb_hybrid_alpha),
                    top_k=top_k,
                    dims=embedder.dims,
                    query_embedding=query_vec,
                ),
                retrieval,
            )
        store.ensure_available(self.db)
        chunk_ids = [chunk["id"] for chunk in chunks]
        if not store.covers(
            self.db,
            tenant_id,
            chunk_ids,
            dims=embedder.dims,
            model=embedder.model,
        ):
            return rank_chunks(query, chunks, top_k=top_k), "bm25"
        query_vec = embedder.embed_texts([query])[0]
        similarities = store.similarities(
            self.db,
            tenant_id,
            chunk_ids,
            query_vec,
            dims=embedder.dims,
            model=embedder.model,
            mode=retrieval,
            top_k=top_k,
        )
        return (
            rank_chunks_with_similarities(
                query,
                chunks,
                similarities,
                mode=retrieval,
                alpha=float(settings.kb_hybrid_alpha),
                top_k=top_k,
            ),
            retrieval,
        )

    def _rank_new_stack(
        self,
        tenant_id: str,
        query: str,
        chunks: Sequence[Dict[str, Any]],
        *,
        mode: str,
        top_k: int,
        rrf_k: int,
    ) -> List[Tuple[Dict[str, Any], float, List[str]]]:
        if not chunks:
            return []
        by_id = {chunk["id"]: chunk for chunk in chunks}
        pool = max(int(top_k) * 5, 20, int(top_k))
        bm25_ranked = self._rank_bm25_new(tenant_id, query, chunks, top_k=pool)
        if mode == "bm25":
            return [
                (by_id[chunk["id"]], score, ["bm25"])
                for chunk, score in bm25_ranked[:top_k]
                if chunk["id"] in by_id
            ]
        vector_ranked = self._rank_vector_new(tenant_id, query, chunks, top_k=pool)
        if mode == "vector":
            if not vector_ranked:
                return [
                    (by_id[chunk["id"]], score, ["bm25"])
                    for chunk, score in bm25_ranked[:top_k]
                    if chunk["id"] in by_id
                ]
            return [
                (by_id[chunk["id"]], score, ["vector"])
                for chunk, score in vector_ranked[:top_k]
                if chunk["id"] in by_id
            ]
        if not vector_ranked:
            return [
                (by_id[chunk["id"]], score, ["bm25"])
                for chunk, score in bm25_ranked[:top_k]
                if chunk["id"] in by_id
            ]
        fused = rrf_fuse(
            [
                ("bm25", [chunk["id"] for chunk, _ in bm25_ranked]),
                ("vector", [chunk["id"] for chunk, _ in vector_ranked]),
            ],
            k=rrf_k,
        )
        hits: List[Tuple[Dict[str, Any], float, List[str]]] = []
        for chunk_id, score, methods in fused:
            chunk = by_id.get(chunk_id)
            if chunk is None:
                continue
            hits.append((chunk, score, methods))
            if len(hits) >= top_k:
                break
        return hits

    def _rank_bm25_new(
        self,
        tenant_id: str,
        query: str,
        chunks: Sequence[Dict[str, Any]],
        *,
        top_k: int,
    ) -> List[Tuple[Dict[str, Any], float]]:
        by_id = {chunk["id"]: chunk for chunk in chunks}
        fts_hits: Optional[List[Tuple[str, float]]] = None
        with self.db.connect() as conn:
            fts_hits = search_bm25(
                conn,
                tenant_id,
                query,
                limit=max(top_k, len(chunks)),
                chunk_ids=list(by_id),
            )
        if fts_hits is None:
            return rank_chunks_lexical(query, chunks, top_k=top_k)
        ranked: List[Tuple[Dict[str, Any], float]] = []
        for chunk_id, score in fts_hits:
            chunk = by_id.get(chunk_id)
            if chunk is None:
                continue
            ranked.append((chunk, score if score > 0 else 0.0001))
            if len(ranked) >= top_k:
                break
        if ranked:
            return ranked
        # No FTS tokens or no FTS hits: keep CJK/lexical fallback available.
        lexical = rank_chunks_lexical(query, chunks, top_k=top_k)
        return lexical

    def _rank_vector_new(
        self,
        tenant_id: str,
        query: str,
        chunks: Sequence[Dict[str, Any]],
        *,
        top_k: int,
    ) -> List[Tuple[Dict[str, Any], float]]:
        ranked, used = self._rank_embedded(
            tenant_id,
            query,
            chunks,
            top_k=top_k,
            mode="vector",
        )
        if used != "vector":
            return []
        return ranked

    def _aligned_vectors(
        self,
        tenant_id: str,
        chunks: Sequence[Dict[str, Any]],
        *,
        dims: int,
        model: str,
    ) -> Optional[List[List[float]]]:
        rows = self.db.fetchall(
            "SELECT chunk_id, dims, embedding, model FROM kb_chunk_embeddings WHERE tenant_id=?",
            (tenant_id,),
        )
        by_id = {row["chunk_id"]: row for row in rows}
        vectors: List[List[float]] = []
        width = dims * 4
        for chunk in chunks:
            row = by_id.get(chunk["id"])
            if not row or int(row["dims"]) != dims or (row.get("model") or "") != model:
                return None
            blob = row["embedding"]
            if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != width:
                return None
            try:
                vec = unpack_embedding(blob)
            except (ValueError, struct.error):
                return None
            if len(vec) != dims:
                return None
            vectors.append(vec)
        return vectors

    def _embed_chunks(
        self, chunks: Sequence[str]
    ) -> Tuple[Optional[List[List[float]]], str, int]:
        if not process_needs_embeddings() or not chunks:
            return None, "", 0
        embedder = get_embedder()
        settings = get_settings()
        get_vector_store(settings).ensure_available(self.db)
        vectors = embedder.embed_texts(list(chunks))
        if len(vectors) != len(chunks):
            raise EmbeddingsError(
                f"embedder returned {len(vectors)} vectors for {len(chunks)} chunks"
            )
        return vectors, embedder.model, embedder.dims

    def _write_embedding(
        self,
        chunk_id: str,
        tenant_id: str,
        vec: Sequence[float],
        *,
        dims: int,
        model: str,
    ) -> None:
        if len(vec) != dims:
            raise EmbeddingsError(
                f"embedding width {len(vec)} does not match PROAGENT_KB_EMBED_DIMS={dims}"
            )
        get_vector_store().upsert(
            self.db,
            chunk_id,
            tenant_id,
            vec,
            dims=dims,
            model=model,
        )

    def _index_chunks(
        self,
        tenant_id: str,
        document_id: str,
        title: str,
        source: str,
        chunks: Sequence[Tuple[str, str]],
    ) -> None:
        with self.db.connect() as conn:
            for chunk_id, content in chunks:
                upsert_chunk(
                    conn,
                    chunk_id=chunk_id,
                    tenant_id=tenant_id,
                    document_id=document_id,
                    content=content,
                    title=title,
                    source=source,
                )

    def _delete_document_rows(
        self,
        tenant_id: str,
        document_id: str,
        *,
        keep_document: bool,
    ) -> None:
        chunks = self.db.fetchall(
            "SELECT id FROM kb_chunks WHERE document_id=? AND tenant_id=?",
            (document_id, tenant_id),
        )
        with self.db.connect() as conn:
            fts_delete_document(conn, tenant_id, document_id)
            for chunk in chunks:
                conn.execute(
                    "DELETE FROM kb_chunk_embeddings WHERE chunk_id=? AND tenant_id=?",
                    (chunk["id"], tenant_id),
                )
            conn.execute(
                "DELETE FROM kb_chunks WHERE document_id=? AND tenant_id=?",
                (document_id, tenant_id),
            )
            if not keep_document:
                conn.execute(
                    "DELETE FROM kb_documents WHERE id=? AND tenant_id=?",
                    (document_id, tenant_id),
                )
        store = get_vector_store()
        chunk_ids = [chunk["id"] for chunk in chunks]
        if chunk_ids and store.kind != "blob":
            store.delete(self.db, chunk_ids)


def _legacy_methods(mode: str) -> List[str]:
    if mode == "vector":
        return ["vector"]
    if mode == "hybrid":
        return ["bm25", "vector"]
    return ["bm25"]


def _normalize_tags(tags: Any) -> List[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        values = [tags]
    elif isinstance(tags, (list, tuple, set)):
        values = list(tags)
    else:
        values = [str(tags)]
    out: List[str] = []
    seen = set()
    for item in values:
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _matches_filters(row: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    meta = loads(row.get("metadata_json") or "{}", {}) or {}
    if not isinstance(meta, dict):
        meta = {}
    tags = _normalize_tags(loads(row.get("tags_json") or "[]", []) or meta.get("tags"))
    for key, expected in filters.items():
        if expected is None:
            continue
        if key == "source":
            if str(row.get("source") or "") != str(expected):
                return False
            continue
        if key == "tags":
            wanted = _normalize_tags(expected)
            if any(tag not in tags for tag in wanted):
                return False
            continue
        if key == "title":
            if str(row.get("title") or "") != str(expected):
                return False
            continue
        actual = meta.get(key, row.get(key))
        if isinstance(expected, (list, tuple, set)):
            actual_list = actual if isinstance(actual, (list, tuple, set)) else [actual]
            if any(item not in actual_list for item in expected):
                return False
            continue
        if actual != expected:
            return False
    return True


def _hit(
    chunk: Dict[str, Any],
    score: float,
    *,
    query: str = "",
    methods: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    content = chunk["content"][:1000]
    document_id = chunk["document_id"]
    return {
        "chunk_id": chunk["id"],
        "document_id": document_id,
        "title": chunk["title"],
        "source": chunk["source"],
        "chunk_index": chunk["chunk_index"],
        "score": round(score, 4),
        "content": content,
        "doc_id": document_id,
        "snippet": snippet_for(chunk["content"], query),
        "retrieval_methods": list(methods or ["bm25"]),
    }
