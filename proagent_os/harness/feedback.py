"""Per-tenant task feedback, prompt-quality analytics, and eval dataset export.

Feedback rows snapshot the prompt versions that actually ran, so later
canary promotions or prompt deletions cannot rewrite historical attribution.
Dataset export can irreversibly redact PII when the tenant DLP policy is
enabled. Audit events never store raw comments or expected outputs.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from proagent_os.db import dumps, get_db, loads, new_id, utcnow
from proagent_os.harness.audit import (
    EVENT_PROMPT_RESOLVED,
    EVENT_TASK_FEEDBACK_DELETED,
    EVENT_TASK_FEEDBACK_RECORDED,
    record_audit_event,
)

logger = logging.getLogger("proagent.feedback")

VALID_SOURCES = frozenset({"human", "auto", "llm_judge"})
VALID_THUMBS = frozenset({-1, 1})
VALID_EXPORT_FORMATS = frozenset({"eval_jsonl", "openai_sft", "dpo"})

MAX_LABEL_CHARS = 64
MAX_COMMENT_CHARS = 4000
MAX_EXPECTED_OUTPUT_CHARS = 32_000
MAX_METADATA_CHARS = 4000
DEFAULT_LIST_LIMIT = 100
MAX_LIST_LIMIT = 500
DEFAULT_EXPORT_LIMIT = 1000
MAX_EXPORT_LIMIT = 5000

class FeedbackError(ValueError):
    """Invalid feedback payload, filter, or export format."""


class FeedbackNotFound(KeyError):
    """The feedback id or target task is missing, or belongs to another tenant."""


def clamp_list_limit(limit: Any, *, default: int = DEFAULT_LIST_LIMIT) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError):
        value = default
    if value < 1:
        return 1
    if value > MAX_LIST_LIMIT:
        return MAX_LIST_LIMIT
    return value


def clamp_export_limit(limit: Any, *, default: int = DEFAULT_EXPORT_LIMIT) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError):
        value = default
    if value < 1:
        return 1
    if value > MAX_EXPORT_LIMIT:
        return MAX_EXPORT_LIMIT
    return value


def record_feedback(
    tenant_id: str,
    task_id: str,
    *,
    rating: Optional[int] = None,
    thumbs: Optional[int] = None,
    label: str = "",
    comment: str = "",
    expected_output: Optional[str] = None,
    source: str = "human",
    actor: str = "",
    metadata: Optional[Mapping[str, Any]] = None,
    role: str = "",
    auth_method: str = "",
    db: Any = None,
) -> Dict[str, Any]:
    """Insert one feedback row for a tenant-owned task.

    Raises :class:`FeedbackNotFound` when the task is missing or belongs to
    another tenant, and :class:`FeedbackError` on validation failure.
    """
    store = db if db is not None else get_db()
    owner = str(tenant_id or "").strip()
    target = str(task_id or "").strip()
    _require_owned_task(owner, target, db=store)

    parsed_rating = _validate_rating(rating)
    parsed_thumbs = _validate_thumbs(thumbs)
    parsed_label = _validate_label(label)
    parsed_comment = _validate_comment(comment)
    parsed_expected = _validate_expected_output(expected_output)
    parsed_source = _validate_source(source)
    parsed_metadata = _validate_metadata(metadata)
    if not _has_signal(
        parsed_rating, parsed_thumbs, parsed_label, parsed_comment, parsed_expected
    ):
        raise FeedbackError(
            "at least one of rating, thumbs, label, comment, or expected_output is required"
        )

    prompt_versions = snapshot_prompt_versions(owner, target, db=store)
    now = utcnow()
    feedback_id = new_id("fb")
    row = {
        "id": feedback_id,
        "tenant_id": owner,
        "task_id": target,
        "rating": parsed_rating,
        "thumbs": parsed_thumbs,
        "label": parsed_label,
        "comment": parsed_comment,
        "expected_output": parsed_expected,
        "source": parsed_source,
        "actor": str(actor or ""),
        "metadata_json": dumps(parsed_metadata),
        "prompt_versions_json": dumps(prompt_versions),
        "created_at": now,
        "updated_at": now,
    }
    store.insert("task_feedback", row)
    public = _public_row(row)
    try:
        record_audit_event(
            owner,
            EVENT_TASK_FEEDBACK_RECORDED,
            task_id=target,
            actor=str(actor or ""),
            role=str(role or ""),
            auth_method=str(auth_method or ""),
            details={
                "feedback_id": feedback_id,
                "rating": parsed_rating,
                "thumbs": parsed_thumbs,
                "label": parsed_label,
                "source": parsed_source,
            },
            db=store,
        )
    except Exception:
        logger.exception(
            "feedback audit failed tenant_id=%s task_id=%s feedback_id=%s",
            owner,
            target,
            feedback_id,
        )
    _annotate_feedback_span(public)
    return public


def list_task_feedback(
    tenant_id: str,
    task_id: str,
    *,
    limit: int = DEFAULT_LIST_LIMIT,
    offset: int = 0,
    db: Any = None,
) -> List[Dict[str, Any]]:
    store = db if db is not None else get_db()
    owner = str(tenant_id or "").strip()
    target = str(task_id or "").strip()
    _require_owned_task(owner, target, db=store)
    capped = clamp_list_limit(limit)
    start = _clamp_offset(offset)
    rows = store.fetchall(
        "SELECT * FROM task_feedback WHERE tenant_id=? AND task_id=? "
        "ORDER BY created_at ASC, id ASC LIMIT ? OFFSET ?",
        (owner, target, capped, start),
    )
    return [_public_row(row) for row in rows]


def list_tenant_feedback(
    tenant_id: str,
    *,
    label: Optional[str] = None,
    source: Optional[str] = None,
    min_rating: Optional[int] = None,
    max_rating: Optional[int] = None,
    thumbs: Optional[int] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    limit: int = DEFAULT_LIST_LIMIT,
    offset: int = 0,
    db: Any = None,
) -> List[Dict[str, Any]]:
    store = db if db is not None else get_db()
    owner = str(tenant_id or "").strip()
    where, params = _filter_clause(
        owner,
        label=label,
        source=source,
        min_rating=min_rating,
        max_rating=max_rating,
        thumbs=thumbs,
        since=since,
        until=until,
    )
    capped = clamp_list_limit(limit)
    start = _clamp_offset(offset)
    rows = store.fetchall(
        f"SELECT * FROM task_feedback WHERE {where} "
        "ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
        tuple(params + [capped, start]),
    )
    return [_public_row(row) for row in rows]


def get_feedback(
    tenant_id: str,
    feedback_id: str,
    *,
    db: Any = None,
) -> Dict[str, Any]:
    store = db if db is not None else get_db()
    row = store.fetchone(
        "SELECT * FROM task_feedback WHERE id=? AND tenant_id=?",
        (str(feedback_id or ""), str(tenant_id or "")),
    )
    if row is None:
        raise FeedbackNotFound(feedback_id)
    return _public_row(row)


def delete_feedback(
    tenant_id: str,
    feedback_id: str,
    *,
    actor: str = "",
    role: str = "",
    auth_method: str = "",
    db: Any = None,
) -> Dict[str, Any]:
    store = db if db is not None else get_db()
    owner = str(tenant_id or "").strip()
    target = str(feedback_id or "").strip()
    existing = store.fetchone(
        "SELECT * FROM task_feedback WHERE id=? AND tenant_id=?",
        (target, owner),
    )
    if existing is None:
        raise FeedbackNotFound(target)
    with store.connect() as conn:
        conn.execute(
            "DELETE FROM task_feedback WHERE id=? AND tenant_id=?",
            (target, owner),
        )
    public = _public_row(existing)
    try:
        record_audit_event(
            owner,
            EVENT_TASK_FEEDBACK_DELETED,
            task_id=str(existing.get("task_id") or ""),
            actor=str(actor or ""),
            role=str(role or ""),
            auth_method=str(auth_method or ""),
            details={
                "feedback_id": target,
                "rating": existing.get("rating"),
                "thumbs": existing.get("thumbs"),
                "label": str(existing.get("label") or ""),
                "source": str(existing.get("source") or ""),
            },
            db=store,
        )
    except Exception:
        logger.exception(
            "feedback delete audit failed tenant_id=%s feedback_id=%s", owner, target
        )
    return public


def summarize_feedback(
    tenant_id: str,
    *,
    since: Optional[str] = None,
    until: Optional[str] = None,
    source: Optional[str] = None,
    label: Optional[str] = None,
    db: Any = None,
) -> Dict[str, Any]:
    store = db if db is not None else get_db()
    owner = str(tenant_id or "").strip()
    where, params = _filter_clause(
        owner,
        label=label,
        source=source,
        since=since,
        until=until,
    )
    rows = store.fetchall(
        f"SELECT * FROM task_feedback WHERE {where} ORDER BY created_at ASC, id ASC",
        tuple(params),
    )
    total = len(rows)
    ratings = [int(row["rating"]) for row in rows if row.get("rating") is not None]
    thumbs_up = sum(1 for row in rows if row.get("thumbs") == 1)
    thumbs_down = sum(1 for row in rows if row.get("thumbs") == -1)
    thumbs_total = thumbs_up + thumbs_down
    by_label: Dict[str, int] = {}
    by_source: Dict[str, int] = {}
    prompt_buckets: Dict[Tuple[str, Any, str], Dict[str, Any]] = {}

    for row in rows:
        label_key = str(row.get("label") or "")
        if label_key:
            by_label[label_key] = by_label.get(label_key, 0) + 1
        source_key = str(row.get("source") or "human")
        by_source[source_key] = by_source.get(source_key, 0) + 1
        for item in _parse_prompt_versions(row.get("prompt_versions_json")):
            key = (
                str(item.get("name") or ""),
                item.get("version"),
                str(item.get("channel") or ""),
            )
            bucket = prompt_buckets.get(key)
            if bucket is None:
                bucket = {
                    "name": key[0],
                    "version": key[1],
                    "channel": key[2],
                    "count": 0,
                    "ratings": [],
                    "thumbs_up_count": 0,
                    "thumbs_down_count": 0,
                }
                prompt_buckets[key] = bucket
            bucket["count"] += 1
            if row.get("rating") is not None:
                bucket["ratings"].append(int(row["rating"]))
            if row.get("thumbs") == 1:
                bucket["thumbs_up_count"] += 1
            elif row.get("thumbs") == -1:
                bucket["thumbs_down_count"] += 1

    by_prompt = []
    for key in sorted(prompt_buckets, key=lambda item: (item[0], item[1] or 0, item[2])):
        bucket = prompt_buckets[key]
        rated = bucket.pop("ratings")
        up = int(bucket["thumbs_up_count"])
        down = int(bucket["thumbs_down_count"])
        judged = up + down
        by_prompt.append(
            {
                "name": bucket["name"],
                "version": bucket["version"],
                "channel": bucket["channel"],
                "count": bucket["count"],
                "avg_rating": _avg(rated),
                "thumbs_up_count": up,
                "thumbs_down_count": down,
                "thumbs_up_rate": (up / judged) if judged else None,
            }
        )

    return {
        "tenant_id": owner,
        "total_count": total,
        "rated_count": len(ratings),
        "avg_rating": _avg(ratings),
        "thumbs_up_count": thumbs_up,
        "thumbs_down_count": thumbs_down,
        "thumbs_up_rate": (thumbs_up / thumbs_total) if thumbs_total else None,
        "by_label": by_label,
        "by_source": by_source,
        "by_prompt": by_prompt,
    }


def export_feedback_dataset(
    tenant_id: str,
    *,
    format: str = "eval_jsonl",
    min_rating: Optional[int] = None,
    max_rating: Optional[int] = None,
    thumbs: Optional[int] = None,
    label: Optional[str] = None,
    only_with_expected_output: bool = False,
    since: Optional[str] = None,
    limit: int = DEFAULT_EXPORT_LIMIT,
    apply_dlp: bool = True,
    db: Any = None,
) -> List[Dict[str, Any]]:
    """Return export records. Callers serialize them as JSONL."""
    store = db if db is not None else get_db()
    owner = str(tenant_id or "").strip()
    export_format = _validate_export_format(format)
    table = "task_feedback" if export_format == "dpo" else ""
    where, params = _filter_clause(
        owner,
        label=label,
        min_rating=min_rating,
        max_rating=max_rating,
        thumbs=thumbs,
        since=since,
        table=table,
    )
    expected_col = "task_feedback.expected_output" if table else "expected_output"
    if only_with_expected_output or export_format == "dpo":
        where += f" AND {expected_col} IS NOT NULL AND TRIM({expected_col}) != ''"
    capped = clamp_export_limit(limit)
    if export_format == "dpo":
        # Apply preference-pair eligibility before LIMIT so rating-only rows
        # cannot crowd newer chosen/rejected pairs out of the export window.
        rows = store.fetchall(
            "SELECT task_feedback.* FROM task_feedback "
            "INNER JOIN tasks ON tasks.id = task_feedback.task_id "
            "AND tasks.tenant_id = task_feedback.tenant_id "
            f"WHERE {where} AND TRIM(COALESCE(tasks.result, '')) != '' "
            "ORDER BY task_feedback.created_at ASC, task_feedback.id ASC LIMIT ?",
            tuple(params + [capped]),
        )
    else:
        rows = store.fetchall(
            f"SELECT * FROM task_feedback WHERE {where} "
            "ORDER BY created_at ASC, id ASC LIMIT ?",
            tuple(params + [capped]),
        )
    records: List[Dict[str, Any]] = []
    for row in rows:
        task = store.fetchone(
            "SELECT id, input, result FROM tasks WHERE id=? AND tenant_id=?",
            (str(row.get("task_id") or ""), owner),
        )
        record = _export_record(export_format, row, task)
        if record is None:
            continue
        if apply_dlp:
            record = _redact_export_record(owner, record)
        records.append(record)
    return records


def export_feedback_jsonl(
    tenant_id: str,
    **kwargs: Any,
) -> str:
    records = export_feedback_dataset(tenant_id, **kwargs)
    if not records:
        return ""
    return "".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in records)


def snapshot_prompt_versions(
    tenant_id: str,
    task_id: str,
    *,
    db: Any = None,
) -> List[Dict[str, Any]]:
    """Deduplicate ``{name, version, channel}`` from ``prompt.resolved`` events."""
    store = db if db is not None else get_db()
    rows = store.fetchall(
        "SELECT details_json FROM task_audit_events "
        "WHERE tenant_id=? AND task_id=? AND event_type=? "
        "ORDER BY created_at ASC, id ASC",
        (str(tenant_id or ""), str(task_id or ""), EVENT_PROMPT_RESOLVED),
    )
    seen = set()
    snapshot: List[Dict[str, Any]] = []
    for row in rows:
        details = loads(str(row.get("details_json") or "{}"), {})
        if not isinstance(details, dict):
            continue
        name = str(details.get("name") or "").strip()
        version = details.get("version")
        channel = str(details.get("channel") or "").strip()
        if not name or version is None:
            continue
        try:
            version_int = int(version)
        except (TypeError, ValueError):
            continue
        key = (name, version_int, channel)
        if key in seen:
            continue
        seen.add(key)
        snapshot.append({"name": name, "version": version_int, "channel": channel})
    return snapshot


def _require_owned_task(tenant_id: str, task_id: str, *, db: Any) -> Dict[str, Any]:
    if not tenant_id or not task_id:
        raise FeedbackNotFound(task_id)
    row = db.fetchone(
        "SELECT id, tenant_id, input, result FROM tasks WHERE id=? AND tenant_id=?",
        (task_id, tenant_id),
    )
    if row is None:
        raise FeedbackNotFound(task_id)
    return row


def _validate_rating(rating: Any) -> Optional[int]:
    if rating is None or rating == "":
        return None
    try:
        value = int(rating)
    except (TypeError, ValueError) as exc:
        raise FeedbackError("rating must be an integer from 1 to 5") from exc
    if value < 1 or value > 5:
        raise FeedbackError("rating must be an integer from 1 to 5")
    return value


def _validate_thumbs(thumbs: Any) -> Optional[int]:
    if thumbs is None or thumbs == "":
        return None
    try:
        value = int(thumbs)
    except (TypeError, ValueError) as exc:
        raise FeedbackError("thumbs must be -1 or 1") from exc
    if value not in VALID_THUMBS:
        raise FeedbackError("thumbs must be -1 or 1")
    return value


def _validate_label(label: Any) -> str:
    text = "" if label is None else str(label).strip()
    if len(text) > MAX_LABEL_CHARS:
        raise FeedbackError(f"label must be at most {MAX_LABEL_CHARS} characters")
    return text


def _validate_comment(comment: Any) -> str:
    text = "" if comment is None else str(comment)
    if len(text) > MAX_COMMENT_CHARS:
        raise FeedbackError(f"comment must be at most {MAX_COMMENT_CHARS} characters")
    return text


def _validate_expected_output(expected_output: Any) -> Optional[str]:
    if expected_output is None:
        return None
    text = str(expected_output)
    if not text.strip():
        return None
    if len(text) > MAX_EXPECTED_OUTPUT_CHARS:
        raise FeedbackError(
            f"expected_output must be at most {MAX_EXPECTED_OUTPUT_CHARS} characters"
        )
    return text


def _validate_source(source: Any) -> str:
    value = str(source or "human").strip() or "human"
    if value not in VALID_SOURCES:
        raise FeedbackError("source must be human, auto, or llm_judge")
    return value


def _validate_metadata(metadata: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise FeedbackError("metadata must be an object")
    payload = dict(metadata)
    encoded = dumps(payload)
    if len(encoded) > MAX_METADATA_CHARS:
        raise FeedbackError(f"metadata must be at most {MAX_METADATA_CHARS} characters")
    return payload


def _validate_export_format(format: Any) -> str:
    value = str(format or "eval_jsonl").strip() or "eval_jsonl"
    if value not in VALID_EXPORT_FORMATS:
        raise FeedbackError("format must be eval_jsonl, openai_sft, or dpo")
    return value


def _has_signal(
    rating: Optional[int],
    thumbs: Optional[int],
    label: str,
    comment: str,
    expected_output: Optional[str],
) -> bool:
    return bool(
        rating is not None
        or thumbs is not None
        or label
        or comment.strip()
        or (expected_output and expected_output.strip())
    )


def _filter_clause(
    tenant_id: str,
    *,
    label: Optional[str] = None,
    source: Optional[str] = None,
    min_rating: Optional[int] = None,
    max_rating: Optional[int] = None,
    thumbs: Optional[int] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    table: str = "",
) -> Tuple[str, List[Any]]:
    prefix = f"{table}." if table else ""
    clauses = [f"{prefix}tenant_id=?"]
    params: List[Any] = [tenant_id]
    if label is not None and str(label).strip():
        clauses.append(f"{prefix}label=?")
        params.append(str(label).strip())
    if source is not None and str(source).strip():
        parsed = _validate_source(source)
        clauses.append(f"{prefix}source=?")
        params.append(parsed)
    if min_rating is not None:
        clauses.append(f"{prefix}rating IS NOT NULL AND {prefix}rating>=?")
        params.append(_validate_rating(min_rating))
    if max_rating is not None:
        clauses.append(f"{prefix}rating IS NOT NULL AND {prefix}rating<=?")
        params.append(_validate_rating(max_rating))
    if thumbs is not None:
        clauses.append(f"{prefix}thumbs=?")
        params.append(_validate_thumbs(thumbs))
    if since is not None and str(since).strip():
        clauses.append(f"{prefix}created_at>=?")
        params.append(str(since).strip())
    if until is not None and str(until).strip():
        clauses.append(f"{prefix}created_at<=?")
        params.append(str(until).strip())
    return " AND ".join(clauses), params


def _clamp_offset(offset: Any) -> int:
    try:
        value = int(offset)
    except (TypeError, ValueError):
        return 0
    return max(0, value)


def _parse_prompt_versions(raw: Any) -> List[Dict[str, Any]]:
    parsed = raw
    if isinstance(raw, str):
        parsed = loads(raw or "[]", [])
    if not isinstance(parsed, list):
        return []
    items: List[Dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        version = item.get("version")
        try:
            version_int = int(version) if version is not None else None
        except (TypeError, ValueError):
            version_int = None
        items.append(
            {
                "name": name,
                "version": version_int,
                "channel": str(item.get("channel") or ""),
            }
        )
    return items


def _public_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    metadata = loads(str(row.get("metadata_json") or "{}"), {})
    if not isinstance(metadata, dict):
        metadata = {}
    rating = row.get("rating")
    thumbs = row.get("thumbs")
    expected = row.get("expected_output")
    return {
        "id": str(row.get("id") or ""),
        "tenant_id": str(row.get("tenant_id") or ""),
        "task_id": str(row.get("task_id") or ""),
        "rating": int(rating) if rating is not None else None,
        "thumbs": int(thumbs) if thumbs is not None else None,
        "label": str(row.get("label") or ""),
        "comment": str(row.get("comment") or ""),
        "expected_output": None if expected is None else str(expected),
        "source": str(row.get("source") or "human"),
        "actor": str(row.get("actor") or ""),
        "metadata": metadata,
        "prompt_versions": _parse_prompt_versions(row.get("prompt_versions_json")),
        "created_at": str(row.get("created_at") or ""),
        "updated_at": str(row.get("updated_at") or ""),
    }


def _export_record(
    export_format: str,
    row: Mapping[str, Any],
    task: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    public = _public_row(row)
    task_input = "" if task is None else str(task.get("input") or "")
    actual = "" if task is None else str(task.get("result") or "")
    expected = public.get("expected_output")
    metadata = {
        "feedback_id": public["id"],
        "task_id": public["task_id"],
        "rating": public["rating"],
        "thumbs": public["thumbs"],
        "label": public["label"],
        "source": public["source"],
        "prompt_versions": public["prompt_versions"],
        "created_at": public["created_at"],
    }
    if export_format == "eval_jsonl":
        return {
            "task_id": public["task_id"],
            "goal": task_input,
            "input": task_input,
            "actual_output": actual,
            "expected_output": expected,
            "rating": public["rating"],
            "thumbs": public["thumbs"],
            "label": public["label"],
            "comment": public["comment"],
            "prompt_versions": public["prompt_versions"],
            "feedback_id": public["id"],
            "created_at": public["created_at"],
        }
    assistant = expected if expected else actual
    if export_format == "openai_sft":
        return {
            "messages": [
                {"role": "user", "content": task_input},
                {"role": "assistant", "content": assistant or ""},
            ],
            "metadata": metadata,
        }
    if not expected or not str(expected).strip() or not actual.strip():
        return None
    return {
        "prompt": task_input,
        "chosen": str(expected),
        "rejected": actual,
        "metadata": metadata,
    }


def _redact_export_record(tenant_id: str, record: Dict[str, Any]) -> Dict[str, Any]:
    try:
        from proagent_os.harness.dlp import MODE_REDACT, load_policy, scrub_value
    except Exception:
        logger.exception("dlp import failed tenant_id=%s", tenant_id)
        return record
    policy = load_policy(tenant_id)
    if not policy.enabled:
        return record
    scrubbed, _result = scrub_value(
        record,
        policy=policy,
        tenant_id=tenant_id,
        mode=MODE_REDACT,
        surface="",
        force_redact=True,
    )
    if isinstance(scrubbed, dict):
        return scrubbed
    return record


def _annotate_feedback_span(feedback: Mapping[str, Any]) -> None:
    try:
        from proagent_os.observability.otel import current_span

        span = current_span()
        if span is None:
            return
        if feedback.get("rating") is not None:
            span.set_attribute("proagent.feedback.rating", int(feedback["rating"]))
        if feedback.get("thumbs") is not None:
            span.set_attribute("proagent.feedback.thumbs", int(feedback["thumbs"]))
        if feedback.get("label"):
            span.set_attribute("proagent.feedback.label", str(feedback["label"]))
        if feedback.get("source"):
            span.set_attribute("proagent.feedback.source", str(feedback["source"]))
    except Exception:
        logger.debug("feedback span annotation skipped", exc_info=True)


def _avg(values: Sequence[int]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def iter_jsonl(records: Iterable[Mapping[str, Any]]) -> Iterable[str]:
    for item in records:
        yield json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
