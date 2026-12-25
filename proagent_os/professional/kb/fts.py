"""SQLite FTS5 BM25 index for knowledge-base chunks.

The virtual table is created by migration ``0022_kb_fts5``. Runtime helpers
keep it in sync on ingest, update, and delete. User queries are tokenized and
quoted before ``MATCH`` so punctuation and FTS operators cannot raise
``sqlite3.OperationalError``. If SQLite was built without FTS5, or a query
has no usable tokens, callers fall back to the in-process BM25 scorer.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from typing import List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

FTS_TABLE = "kb_chunks_fts"

_EN_TOKEN = re.compile(r"[a-z0-9_]+", re.I)
_CJK_CHAR = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

FTS_CREATE_SQL = f"""
CREATE VIRTUAL TABLE IF NOT EXISTS {FTS_TABLE} USING fts5(
    chunk_id UNINDEXED,
    tenant_id UNINDEXED,
    document_id UNINDEXED,
    body,
    tokenize = 'unicode61 remove_diacritics 2'
)
"""


def fts5_available(conn: sqlite3.Connection) -> bool:
    """True when this SQLite build can create FTS5 virtual tables."""
    try:
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp._kb_fts5_probe USING fts5(x)")
        conn.execute("DROP TABLE IF EXISTS temp._kb_fts5_probe")
        return True
    except sqlite3.OperationalError:
        return False


def fts_table_ready(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (FTS_TABLE,),
    ).fetchone()
    return row is not None


def lexical_tokens(text: str) -> List[str]:
    """English words plus CJK unigrams and consecutive bigrams."""
    raw = text or ""
    tokens = [tok.lower() for tok in _EN_TOKEN.findall(raw)]
    chars = _CJK_CHAR.findall(raw)
    tokens.extend(chars)
    tokens.extend(chars[i] + chars[i + 1] for i in range(len(chars) - 1))
    # Preserve order while dropping duplicates so MATCH stays short.
    seen = set()
    ordered: List[str] = []
    for tok in tokens:
        if tok and tok not in seen:
            seen.add(tok)
            ordered.append(tok)
    return ordered


def expand_index_text(*parts: str) -> str:
    """Original text plus CJK unigrams/bigrams so unicode61 can MATCH them."""
    raw = " ".join(part for part in parts if part)
    extra = lexical_tokens(raw)
    if not extra:
        return raw
    return raw + " " + " ".join(extra)


def quote_fts_token(token: str) -> str:
    return '"' + token.replace('"', '""') + '"'


def build_fts_match(query: str) -> Optional[str]:
    """Return a safe FTS5 MATCH string, or None when the query has no tokens.

    Every token is quoted, so ``AND`` / ``OR`` / ``NOT`` / ``-`` / ``:`` /
    ``*`` / ``"`` are treated as literals rather than operators.
    """
    tokens = lexical_tokens(query)
    if not tokens:
        return None
    return " AND ".join(quote_fts_token(tok) for tok in tokens)


def ensure_fts_schema(conn: sqlite3.Connection) -> bool:
    """Create the FTS table when FTS5 is available. Never raises."""
    if fts_table_ready(conn):
        return True
    if not fts5_available(conn):
        logger.info("SQLite FTS5 is unavailable; KB search will use in-process BM25")
        return False
    try:
        conn.execute(FTS_CREATE_SQL)
        return True
    except sqlite3.OperationalError as exc:
        logger.info("KB FTS5 table could not be created (%s); using in-process BM25", exc)
        return False


def upsert_chunk(
    conn: sqlite3.Connection,
    *,
    chunk_id: str,
    tenant_id: str,
    document_id: str,
    content: str,
    title: str = "",
    source: str = "",
) -> None:
    if not fts_table_ready(conn) and not ensure_fts_schema(conn):
        return
    conn.execute(f"DELETE FROM {FTS_TABLE} WHERE chunk_id=?", (chunk_id,))
    conn.execute(
        f"INSERT INTO {FTS_TABLE} (chunk_id, tenant_id, document_id, body) VALUES (?, ?, ?, ?)",
        (chunk_id, tenant_id, document_id, expand_index_text(content, title, source)),
    )


def delete_chunk(conn: sqlite3.Connection, chunk_id: str) -> None:
    if not fts_table_ready(conn):
        return
    conn.execute(f"DELETE FROM {FTS_TABLE} WHERE chunk_id=?", (chunk_id,))


def delete_document(conn: sqlite3.Connection, tenant_id: str, document_id: str) -> None:
    if not fts_table_ready(conn):
        return
    conn.execute(
        f"DELETE FROM {FTS_TABLE} WHERE tenant_id=? AND document_id=?",
        (tenant_id, document_id),
    )


def backfill_chunks(conn: sqlite3.Connection) -> int:
    """Index chunks that are missing from the FTS table. Idempotent."""
    if not ensure_fts_schema(conn):
        return 0
    rows = conn.execute(
        """
        SELECT c.id, c.tenant_id, c.document_id, c.content, d.title, d.source
        FROM kb_chunks c
        JOIN kb_documents d ON d.id = c.document_id
        """
    ).fetchall()
    existing = {
        row[0]
        for row in conn.execute(f"SELECT chunk_id FROM {FTS_TABLE}").fetchall()
    }
    written = 0
    for row in rows:
        chunk_id = row[0]
        if chunk_id in existing:
            continue
        upsert_chunk(
            conn,
            chunk_id=chunk_id,
            tenant_id=row[1],
            document_id=row[2],
            content=row[3] or "",
            title=row[4] or "",
            source=row[5] or "",
        )
        written += 1
    return written


def search_bm25(
    conn: sqlite3.Connection,
    tenant_id: str,
    query: str,
    *,
    limit: int,
    chunk_ids: Optional[Sequence[str]] = None,
) -> Optional[List[Tuple[str, float]]]:
    """Return ``(chunk_id, score)`` ranked by FTS5 BM25, best first.

    ``None`` means FTS5 could not run and the caller should fall back.
    An empty list means FTS ran and found nothing. Scores are positive
    (``-bm25()``) so larger is better.
    """
    match = build_fts_match(query)
    if match is None:
        return []
    if not fts_table_ready(conn) and not ensure_fts_schema(conn):
        return None
    allowed = [chunk_id for chunk_id in chunk_ids if chunk_id] if chunk_ids is not None else None
    if allowed is not None and not allowed:
        return []
    fetch_limit = max(int(limit), 1)
    try:
        if allowed is None:
            sql = (
                f"SELECT chunk_id, bm25({FTS_TABLE}) AS rank "
                f"FROM {FTS_TABLE} "
                f"WHERE {FTS_TABLE} MATCH ? AND tenant_id=? "
                f"ORDER BY rank ASC LIMIT ?"
            )
            rows = conn.execute(sql, (match, tenant_id, fetch_limit)).fetchall()
        else:
            # Restrict to allowed ids before LIMIT so higher-ranking excluded
            # chunks cannot crowd valid matches out of the result window.
            _install_allowed_chunks(conn, allowed)
            sql = (
                f"SELECT {FTS_TABLE}.chunk_id, bm25({FTS_TABLE}) AS rank "
                f"FROM {FTS_TABLE} "
                f"JOIN kb_bm25_allowed ON kb_bm25_allowed.chunk_id = {FTS_TABLE}.chunk_id "
                f"WHERE {FTS_TABLE} MATCH ? AND {FTS_TABLE}.tenant_id=? "
                f"ORDER BY rank ASC LIMIT ?"
            )
            rows = conn.execute(sql, (match, tenant_id, fetch_limit)).fetchall()
    except sqlite3.OperationalError as exc:
        logger.info("KB FTS5 MATCH failed (%s); falling back to in-process BM25", exc)
        return None
    hits: List[Tuple[str, float]] = []
    for row in rows:
        chunk_id = row[0]
        # sqlite bm25() is more negative for better matches.
        score = -float(row[1])
        hits.append((chunk_id, score))
        if len(hits) >= limit:
            break
    return hits


def _install_allowed_chunks(conn: sqlite3.Connection, chunk_ids: Sequence[str]) -> None:
    """Load allowed chunk ids into a connection-local temp table."""
    conn.execute(
        "CREATE TEMP TABLE IF NOT EXISTS kb_bm25_allowed (chunk_id TEXT PRIMARY KEY)"
    )
    conn.execute("DELETE FROM kb_bm25_allowed")
    conn.executemany(
        "INSERT OR IGNORE INTO kb_bm25_allowed (chunk_id) VALUES (?)",
        [(chunk_id,) for chunk_id in chunk_ids],
    )


def snippet_for(content: str, query: str, *, max_chars: int = 240) -> str:
    text = content or ""
    if len(text) <= max_chars:
        return text
    tokens = lexical_tokens(query)
    lower = text.lower()
    idx = -1
    for tok in tokens:
        found = lower.find(tok.lower())
        if found >= 0:
            idx = found
            break
    if idx < 0:
        return text[:max_chars]
    start = max(0, idx - max_chars // 4)
    end = min(len(text), start + max_chars)
    snippet = text[start:end]
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"
    return snippet
