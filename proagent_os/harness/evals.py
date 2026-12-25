"""Automated eval suites, deterministic graders, and prompt-regression gates.

Suites store cases (goals plus optional expected output, tools, and
assertions). A run executes each case through the existing orchestrator,
scores the result with stdlib graders, and can pin one prompt version for
``suite.prompt_key`` without changing live canary weights.

``llm_judge`` is optional. Mock mode returns a deterministic verdict so CI
stays offline. Import-from-feedback copies tenant tasks plus feedback rows
and applies outbound DLP scrubbing before the case is stored.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from proagent_os.db import dumps, get_db, loads, new_id, utcnow
from proagent_os.harness.audit import (
    EVENT_EVAL_CASE_CREATED,
    EVENT_EVAL_CASE_DELETED,
    EVENT_EVAL_CASES_IMPORTED,
    EVENT_EVAL_RUN_COMPLETED,
    EVENT_EVAL_RUN_STARTED,
    EVENT_EVAL_SUITE_CREATED,
    EVENT_EVAL_SUITE_DELETED,
    record_audit_event,
)
from proagent_os.harness.loop import tool_trajectory
from proagent_os.harness.prompts import (
    PromptNotFound,
    PromptRegistryError,
    get_prompt_version,
    pinned_prompt_versions,
    validate_prompt_name,
)
from proagent_os.harness.quotas import TenantQuotaExceeded, check_tenant_quota
from proagent_os.harness.structured_output import (
    OutputSchemaError,
    parse_and_validate,
    validate_output_schema,
)

logger = logging.getLogger("proagent.evals")

SUITE_NAME_RE = re.compile(r"^[a-zA-Z0-9._ -]{1,80}$")
MAX_NAME_CHARS = 80
MAX_DESCRIPTION_CHARS = 2000
MAX_GOAL_CHARS = 16_000
MAX_EXPECTED_OUTPUT_CHARS = 32_000
MAX_JSON_CHARS = 16_000
MAX_CASES_PER_SUITE = 500
MAX_GRADERS = 32
MAX_REGEX_PATTERN = 200
MAX_REGEX_HAYSTACK = 32_000
REGEX_TIMEOUT_S = 0.25
MAX_OUTPUT_PREVIEW = 2000
DEFAULT_LIST_LIMIT = 100
MAX_LIST_LIMIT = 500
DEFAULT_IMPORT_LIMIT = 100
MAX_IMPORT_LIMIT = 500
DEFAULT_JUDGE_MIN_SCORE = 0.7

GRADER_TYPES = frozenset(
    {
        "contains",
        "not_contains",
        "regex",
        "exact_match",
        "json_schema",
        "tool_called",
        "tool_not_called",
        "max_latency_ms",
        "max_cost_usd",
        "llm_judge",
    }
)
THRESHOLD_KEYS = frozenset(
    {
        "min_pass_rate",
        "max_pass_rate_drop",
        "max_score_drop",
        "max_cost_increase_ratio",
    }
)

EVAL_JUDGE_SYSTEM = (
    "You are an eval suite judge for a ProAgent eval case. "
    "Score the model output against the rubric from 0 to 1. "
    'Reply with JSON only: {"score": 0.0, "passed": true or false, "reason": "one or two sentences"}. '
    "Do not call tools. Do not add a preamble."
)
MOCK_EVAL_JUDGE_PASS_REASON = (
    "Mock eval judge: the output is present and addresses the rubric."
)
MOCK_EVAL_JUDGE_FAIL_REASON = (
    "Mock eval judge: the output is empty or the rubric asked to fail."
)

_NESTED_QUANTIFIER_RE = re.compile(
    r"(\([^)]*[+*][^)]*\)|\[[^\]]*\])[+*{]"
)
_BACKREF_RE = re.compile(r"\\[1-9]")


class EvalError(ValueError):
    """Invalid suite, case, grader, threshold, or run payload."""


class EvalNotFound(KeyError):
    """The suite, case, or run is missing, or belongs to another tenant."""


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


def create_suite(
    tenant_id: str,
    name: str,
    *,
    description: str = "",
    prompt_key: str = "",
    graders: Optional[Sequence[Any]] = None,
    thresholds: Optional[Mapping[str, Any]] = None,
    actor: str = "",
    role: str = "",
    auth_method: str = "",
    db: Any = None,
) -> Dict[str, Any]:
    store = db if db is not None else get_db()
    owner = _require_tenant_id(tenant_id)
    parsed_name = _validate_suite_name(name)
    parsed_description = _validate_description(description)
    parsed_prompt_key = _validate_optional_prompt_key(prompt_key)
    parsed_graders = normalize_graders(graders)
    parsed_thresholds = normalize_thresholds(thresholds)
    now = utcnow()
    suite_id = new_id("esu")
    row = {
        "id": suite_id,
        "tenant_id": owner,
        "name": parsed_name,
        "description": parsed_description,
        "prompt_key": parsed_prompt_key,
        "graders_json": dumps(parsed_graders),
        "thresholds_json": dumps(parsed_thresholds),
        "created_at": now,
        "updated_at": now,
    }
    store.insert("eval_suites", row)
    public = _public_suite(row)
    _audit(
        owner,
        EVENT_EVAL_SUITE_CREATED,
        actor=actor,
        role=role,
        auth_method=auth_method,
        details={"suite_id": suite_id, "name": parsed_name, "prompt_key": parsed_prompt_key},
        db=store,
    )
    return public


def list_suites(
    tenant_id: str,
    *,
    limit: int = DEFAULT_LIST_LIMIT,
    offset: int = 0,
    db: Any = None,
) -> List[Dict[str, Any]]:
    store = db if db is not None else get_db()
    owner = _require_tenant_id(tenant_id)
    rows = store.fetchall(
        "SELECT * FROM eval_suites WHERE tenant_id=? "
        "ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
        (owner, clamp_list_limit(limit), max(0, int(offset or 0))),
    )
    return [_public_suite(row) for row in rows]


def get_suite(tenant_id: str, suite_id: str, *, db: Any = None) -> Dict[str, Any]:
    return _public_suite(_require_suite(tenant_id, suite_id, db=db))


def delete_suite(
    tenant_id: str,
    suite_id: str,
    *,
    actor: str = "",
    role: str = "",
    auth_method: str = "",
    db: Any = None,
) -> Dict[str, Any]:
    store = db if db is not None else get_db()
    suite = _require_suite(tenant_id, suite_id, db=store)
    owner = str(suite["tenant_id"])
    sid = str(suite["id"])
    with store.connect() as conn:
        conn.execute(
            "DELETE FROM eval_case_results WHERE tenant_id=? AND run_id IN "
            "(SELECT id FROM eval_runs WHERE suite_id=? AND tenant_id=?)",
            (owner, sid, owner),
        )
        conn.execute(
            "DELETE FROM eval_runs WHERE suite_id=? AND tenant_id=?",
            (sid, owner),
        )
        conn.execute(
            "DELETE FROM eval_cases WHERE suite_id=? AND tenant_id=?",
            (sid, owner),
        )
        conn.execute(
            "DELETE FROM eval_suites WHERE id=? AND tenant_id=?",
            (sid, owner),
        )
    _audit(
        owner,
        EVENT_EVAL_SUITE_DELETED,
        actor=actor,
        role=role,
        auth_method=auth_method,
        details={"suite_id": sid, "name": suite.get("name")},
        db=store,
    )
    return {"deleted": True, "id": sid}


def create_case(
    tenant_id: str,
    suite_id: str,
    goal: str,
    *,
    expected_output: Optional[str] = None,
    expected_tools: Optional[Sequence[Any]] = None,
    assertions: Optional[Sequence[Any]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    source_task_id: Optional[str] = None,
    actor: str = "",
    role: str = "",
    auth_method: str = "",
    db: Any = None,
) -> Dict[str, Any]:
    store = db if db is not None else get_db()
    suite = _require_suite(tenant_id, suite_id, db=store)
    owner = str(suite["tenant_id"])
    count_row = store.fetchone(
        "SELECT COUNT(*) AS n FROM eval_cases WHERE suite_id=? AND tenant_id=?",
        (str(suite["id"]), owner),
    )
    if int((count_row or {}).get("n") or 0) >= MAX_CASES_PER_SUITE:
        raise EvalError(f"suite cannot exceed {MAX_CASES_PER_SUITE} cases")
    parsed_goal = _validate_goal(goal)
    parsed_expected = _validate_expected_output(expected_output)
    parsed_tools = _validate_expected_tools(expected_tools)
    parsed_assertions = normalize_graders(assertions)
    parsed_metadata = _validate_metadata(metadata)
    source = None if not source_task_id else str(source_task_id).strip() or None
    now = utcnow()
    case_id = new_id("ecs")
    row = {
        "id": case_id,
        "suite_id": str(suite["id"]),
        "tenant_id": owner,
        "goal": parsed_goal,
        "expected_output": parsed_expected,
        "expected_tools_json": dumps(parsed_tools),
        "assertions_json": dumps(parsed_assertions),
        "metadata_json": dumps(parsed_metadata),
        "source_task_id": source,
        "created_at": now,
    }
    store.insert("eval_cases", row)
    public = _public_case(row)
    _audit(
        owner,
        EVENT_EVAL_CASE_CREATED,
        actor=actor,
        role=role,
        auth_method=auth_method,
        details={"suite_id": suite["id"], "case_id": case_id, "source_task_id": source},
        db=store,
    )
    return public


def list_cases(
    tenant_id: str,
    suite_id: str,
    *,
    limit: int = DEFAULT_LIST_LIMIT,
    offset: int = 0,
    db: Any = None,
) -> List[Dict[str, Any]]:
    store = db if db is not None else get_db()
    suite = _require_suite(tenant_id, suite_id, db=store)
    rows = store.fetchall(
        "SELECT * FROM eval_cases WHERE suite_id=? AND tenant_id=? "
        "ORDER BY created_at ASC, id ASC LIMIT ? OFFSET ?",
        (
            str(suite["id"]),
            str(suite["tenant_id"]),
            clamp_list_limit(limit),
            max(0, int(offset or 0)),
        ),
    )
    return [_public_case(row) for row in rows]


def delete_case(
    tenant_id: str,
    suite_id: str,
    case_id: str,
    *,
    actor: str = "",
    role: str = "",
    auth_method: str = "",
    db: Any = None,
) -> Dict[str, Any]:
    store = db if db is not None else get_db()
    case = _require_case(tenant_id, suite_id, case_id, db=store)
    owner = str(case["tenant_id"])
    cid = str(case["id"])
    with store.connect() as conn:
        conn.execute(
            "DELETE FROM eval_case_results WHERE case_id=? AND tenant_id=?",
            (cid, owner),
        )
        conn.execute(
            "DELETE FROM eval_cases WHERE id=? AND tenant_id=?",
            (cid, owner),
        )
    _audit(
        owner,
        EVENT_EVAL_CASE_DELETED,
        actor=actor,
        role=role,
        auth_method=auth_method,
        details={"suite_id": suite_id, "case_id": cid},
        db=store,
    )
    return {"deleted": True, "id": cid}


def import_cases_from_feedback(
    tenant_id: str,
    suite_id: str,
    *,
    min_rating: Optional[int] = None,
    max_rating: Optional[int] = None,
    thumbs: Optional[int] = None,
    label: Optional[str] = None,
    only_with_expected_output: bool = False,
    since: Optional[str] = None,
    limit: int = DEFAULT_IMPORT_LIMIT,
    actor: str = "",
    role: str = "",
    auth_method: str = "",
    db: Any = None,
) -> Dict[str, Any]:
    """Copy tenant tasks + feedback into eval cases after outbound DLP scrubbing."""
    from proagent_os.harness.feedback import FeedbackError, export_feedback_dataset

    store = db if db is not None else get_db()
    suite = _require_suite(tenant_id, suite_id, db=store)
    owner = str(suite["tenant_id"])
    try:
        records = export_feedback_dataset(
            owner,
            format="eval_jsonl",
            min_rating=min_rating,
            max_rating=max_rating,
            thumbs=thumbs,
            label=label,
            only_with_expected_output=only_with_expected_output,
            since=since,
            limit=min(MAX_IMPORT_LIMIT, max(1, int(limit or DEFAULT_IMPORT_LIMIT))),
            apply_dlp=True,
        )
    except FeedbackError as exc:
        raise EvalError(str(exc)) from exc

    existing = {
        str(row.get("source_task_id") or "")
        for row in store.fetchall(
            "SELECT source_task_id FROM eval_cases WHERE suite_id=? AND tenant_id=?",
            (str(suite["id"]), owner),
        )
        if row.get("source_task_id")
    }
    imported: List[Dict[str, Any]] = []
    skipped = 0
    for record in records:
        task_id = str(record.get("task_id") or "").strip()
        goal = str(record.get("goal") or record.get("input") or "").strip()
        if not goal:
            skipped += 1
            continue
        if task_id and task_id in existing:
            skipped += 1
            continue
        expected = record.get("expected_output")
        if expected is None or not str(expected).strip():
            expected = record.get("actual_output")
        scrubbed = _scrub_stored_case(
            owner,
            {
                "goal": goal,
                "expected_output": None if expected is None else str(expected),
                "metadata": {
                    "feedback_id": record.get("feedback_id"),
                    "rating": record.get("rating"),
                    "thumbs": record.get("thumbs"),
                    "label": record.get("label"),
                    "prompt_versions": record.get("prompt_versions") or [],
                    "imported_from": "feedback",
                },
            },
        )
        created = create_case(
            owner,
            str(suite["id"]),
            str(scrubbed.get("goal") or goal),
            expected_output=scrubbed.get("expected_output"),
            metadata=scrubbed.get("metadata") if isinstance(scrubbed.get("metadata"), dict) else {},
            source_task_id=task_id or None,
            actor=actor,
            role=role,
            auth_method=auth_method,
            db=store,
        )
        imported.append(created)
        if task_id:
            existing.add(task_id)
    _audit(
        owner,
        EVENT_EVAL_CASES_IMPORTED,
        actor=actor,
        role=role,
        auth_method=auth_method,
        details={
            "suite_id": suite["id"],
            "imported": len(imported),
            "skipped": skipped,
        },
        db=store,
    )
    return {
        "suite_id": suite["id"],
        "imported": len(imported),
        "skipped": skipped,
        "items": imported,
    }


async def run_suite(
    tenant_id: str,
    suite_id: str,
    *,
    prompt_version: Optional[int] = None,
    baseline_run_id: Optional[str] = None,
    actor: str = "",
    role: str = "",
    auth_method: str = "",
    db: Any = None,
) -> Dict[str, Any]:
    store = db if db is not None else get_db()
    suite = _require_suite(tenant_id, suite_id, db=store)
    owner = str(suite["tenant_id"])
    public_suite = _public_suite(suite)
    cases = list_cases(owner, str(suite["id"]), limit=MAX_CASES_PER_SUITE, db=store)
    if not cases:
        raise EvalError("suite has no cases")

    prompt_key = str(public_suite.get("prompt_key") or "")
    pinned_version = _validate_optional_prompt_version(prompt_version)
    if pinned_version is not None:
        if not prompt_key:
            raise EvalError("prompt_version requires suite.prompt_key")
        try:
            get_prompt_version(owner, prompt_key, pinned_version)
        except PromptNotFound as exc:
            raise EvalError(str(exc) or "prompt version not found") from exc
        except PromptRegistryError as exc:
            raise EvalError(str(exc)) from exc

    baseline = None
    baseline_id = None if not baseline_run_id else str(baseline_run_id).strip() or None
    if baseline_id:
        baseline = _require_run(owner, baseline_id, db=store)
        if str(baseline.get("suite_id") or "") != str(suite["id"]):
            raise EvalError("baseline_run_id must belong to the same suite")

    check_tenant_quota(owner)

    now = utcnow()
    run_id = new_id("ern")
    run_row = {
        "id": run_id,
        "suite_id": str(suite["id"]),
        "tenant_id": owner,
        "status": "running",
        "prompt_key": prompt_key,
        "prompt_version": pinned_version,
        "baseline_run_id": baseline_id,
        "total_cases": len(cases),
        "passed_cases": 0,
        "failed_cases": 0,
        "pass_rate": 0.0,
        "avg_score": 0.0,
        "avg_latency_ms": 0.0,
        "total_tokens": 0,
        "total_cost_usd": 0.0,
        "regression_gate_passed": None,
        "regression_summary_json": dumps({}),
        "created_at": now,
        "completed_at": None,
    }
    store.insert("eval_runs", run_row)
    _audit(
        owner,
        EVENT_EVAL_RUN_STARTED,
        actor=actor,
        role=role,
        auth_method=auth_method,
        details={
            "suite_id": suite["id"],
            "run_id": run_id,
            "prompt_key": prompt_key,
            "prompt_version": pinned_version,
            "baseline_run_id": baseline_id,
            "total_cases": len(cases),
        },
        db=store,
    )

    pins = {prompt_key: pinned_version} if prompt_key and pinned_version is not None else None
    results: List[Dict[str, Any]] = []
    try:
        with pinned_prompt_versions(pins):
            for index, case in enumerate(cases):
                try:
                    check_tenant_quota(owner)
                except TenantQuotaExceeded as exc:
                    if not results:
                        raise
                    for remaining in cases[index:]:
                        results.append(
                            _quota_skipped_result(
                                owner,
                                remaining,
                                run_id=run_id,
                                error=str(exc),
                                db=store,
                            )
                        )
                    break
                results.append(
                    await _run_one_case(
                        owner,
                        public_suite,
                        case,
                        run_id=run_id,
                        db=store,
                    )
                )
    except TenantQuotaExceeded:
        store.update(
            "eval_runs",
            {
                "status": "failed",
                "completed_at": utcnow(),
                "regression_summary_json": dumps({"error": "tenant_quota_exceeded"}),
            },
            "id=? AND tenant_id=?",
            (run_id, owner),
        )
        raise
    except Exception as exc:
        store.update(
            "eval_runs",
            {
                "status": "failed",
                "completed_at": utcnow(),
                "regression_summary_json": dumps({"error": str(exc)}),
            },
            "id=? AND tenant_id=?",
            (run_id, owner),
        )
        logger.exception("eval run failed tenant_id=%s run_id=%s", owner, run_id)
        raise

    summary = _aggregate_results(results)
    comparison = None
    if baseline is not None:
        comparison = compare_runs(
            owner,
            run_id,
            str(baseline["id"]),
            db=store,
            current_override={**run_row, **summary, "id": run_id},
            current_results=results,
        )
    gate_passed, gate_summary = evaluate_regression_gate(
        summary,
        thresholds=public_suite.get("thresholds") or {},
        comparison=comparison,
    )
    completed_at = utcnow()
    store.update(
        "eval_runs",
        {
            "status": "completed",
            "total_cases": summary["total_cases"],
            "passed_cases": summary["passed_cases"],
            "failed_cases": summary["failed_cases"],
            "pass_rate": summary["pass_rate"],
            "avg_score": summary["avg_score"],
            "avg_latency_ms": summary["avg_latency_ms"],
            "total_tokens": summary["total_tokens"],
            "total_cost_usd": summary["total_cost_usd"],
            "regression_gate_passed": 1 if gate_passed else 0,
            "regression_summary_json": dumps(gate_summary),
            "completed_at": completed_at,
        },
        "id=? AND tenant_id=?",
        (run_id, owner),
    )
    _audit(
        owner,
        EVENT_EVAL_RUN_COMPLETED,
        actor=actor,
        role=role,
        auth_method=auth_method,
        details={
            "suite_id": suite["id"],
            "run_id": run_id,
            "pass_rate": summary["pass_rate"],
            "avg_score": summary["avg_score"],
            "regression_gate_passed": gate_passed,
        },
        db=store,
    )
    return get_run(owner, run_id, db=store)


def list_runs(
    tenant_id: str,
    suite_id: str,
    *,
    limit: int = DEFAULT_LIST_LIMIT,
    offset: int = 0,
    db: Any = None,
) -> List[Dict[str, Any]]:
    store = db if db is not None else get_db()
    suite = _require_suite(tenant_id, suite_id, db=store)
    rows = store.fetchall(
        "SELECT * FROM eval_runs WHERE suite_id=? AND tenant_id=? "
        "ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
        (
            str(suite["id"]),
            str(suite["tenant_id"]),
            clamp_list_limit(limit),
            max(0, int(offset or 0)),
        ),
    )
    return [_public_run(row) for row in rows]


def get_run(
    tenant_id: str,
    run_id: str,
    *,
    include_results: bool = True,
    db: Any = None,
) -> Dict[str, Any]:
    store = db if db is not None else get_db()
    run = _require_run(tenant_id, run_id, db=store)
    public = _public_run(run)
    if include_results:
        rows = store.fetchall(
            "SELECT * FROM eval_case_results WHERE run_id=? AND tenant_id=? "
            "ORDER BY created_at ASC, id ASC",
            (str(run["id"]), str(run["tenant_id"])),
        )
        public["results"] = [_public_case_result(row) for row in rows]
    return public


def compare_runs(
    tenant_id: str,
    run_id: str,
    baseline_run_id: str,
    *,
    db: Any = None,
    current_override: Optional[Mapping[str, Any]] = None,
    current_results: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    store = db if db is not None else get_db()
    current = dict(current_override) if current_override is not None else _require_run(
        tenant_id, run_id, db=store
    )
    baseline = _require_run(tenant_id, baseline_run_id, db=store)
    if str(current.get("tenant_id") or tenant_id) != str(baseline.get("tenant_id") or ""):
        raise EvalNotFound(run_id)
    if str(current.get("suite_id") or "") != str(baseline.get("suite_id") or ""):
        raise EvalError("runs must belong to the same suite")

    current_map = _result_pass_map(
        current_results
        if current_results is not None
        else _load_result_rows(store, str(current.get("id") or run_id), tenant_id)
    )
    baseline_map = _result_pass_map(
        _load_result_rows(store, str(baseline["id"]), tenant_id)
    )
    current_pass = _as_float(current.get("pass_rate"))
    baseline_pass = _as_float(baseline.get("pass_rate"))
    current_score = _as_float(current.get("avg_score"))
    baseline_score = _as_float(baseline.get("avg_score"))
    current_cost = _as_float(current.get("total_cost_usd"))
    baseline_cost = _as_float(baseline.get("total_cost_usd"))
    cost_increased_from_zero = baseline_cost <= 0 and current_cost > 0
    cost_ratio: Optional[float]
    if baseline_cost > 0:
        cost_ratio = round(current_cost / baseline_cost, 6)
    elif current_cost <= 0:
        cost_ratio = 1.0
    else:
        cost_ratio = None

    case_ids = sorted(set(current_map) | set(baseline_map))
    regressed: List[str] = []
    improved: List[str] = []
    for case_id in case_ids:
        now_passed = current_map.get(case_id)
        was_passed = baseline_map.get(case_id)
        if was_passed is True and now_passed is False:
            regressed.append(case_id)
        elif was_passed is False and now_passed is True:
            improved.append(case_id)

    reasons: List[str] = []
    pass_rate_delta = round(current_pass - baseline_pass, 6)
    avg_score_delta = round(current_score - baseline_score, 6)
    if pass_rate_delta < 0:
        reasons.append(f"pass_rate dropped by {abs(pass_rate_delta):.4f}")
    if avg_score_delta < 0:
        reasons.append(f"avg_score dropped by {abs(avg_score_delta):.4f}")
    if regressed:
        reasons.append(f"{len(regressed)} case(s) regressed")
    return {
        "run_id": str(current.get("id") or run_id),
        "baseline_run_id": str(baseline["id"]),
        "suite_id": str(current.get("suite_id") or baseline.get("suite_id") or ""),
        "pass_rate_delta": pass_rate_delta,
        "avg_score_delta": avg_score_delta,
        "cost_increase_ratio": cost_ratio,
        "cost_increased_from_zero": cost_increased_from_zero,
        "regressed_case_ids": regressed,
        "improved_case_ids": improved,
        "reasons": reasons,
        "current": {
            "pass_rate": current_pass,
            "avg_score": current_score,
            "total_cost_usd": current_cost,
        },
        "baseline": {
            "pass_rate": baseline_pass,
            "avg_score": baseline_score,
            "total_cost_usd": baseline_cost,
        },
    }


def evaluate_regression_gate(
    summary: Mapping[str, Any],
    *,
    thresholds: Optional[Mapping[str, Any]] = None,
    comparison: Optional[Mapping[str, Any]] = None,
) -> Tuple[bool, Dict[str, Any]]:
    parsed = normalize_thresholds(thresholds)
    reasons: List[str] = []
    pass_rate = _as_float(summary.get("pass_rate"))
    avg_score = _as_float(summary.get("avg_score"))
    min_pass_rate = parsed.get("min_pass_rate")
    if min_pass_rate is not None and pass_rate + 1e-12 < float(min_pass_rate):
        reasons.append(
            f"pass_rate {pass_rate:.4f} is below min_pass_rate {float(min_pass_rate):.4f}"
        )

    payload: Dict[str, Any] = {
        "pass_rate": pass_rate,
        "avg_score": avg_score,
        "pass_rate_delta": None,
        "avg_score_delta": None,
        "regressed_case_ids": [],
        "improved_case_ids": [],
        "reasons": reasons,
        "thresholds": parsed,
    }
    if comparison:
        payload["pass_rate_delta"] = comparison.get("pass_rate_delta")
        payload["avg_score_delta"] = comparison.get("avg_score_delta")
        payload["regressed_case_ids"] = list(comparison.get("regressed_case_ids") or [])
        payload["improved_case_ids"] = list(comparison.get("improved_case_ids") or [])
        payload["cost_increase_ratio"] = comparison.get("cost_increase_ratio")
        payload["cost_increased_from_zero"] = bool(
            comparison.get("cost_increased_from_zero")
        )
        payload["baseline_run_id"] = comparison.get("baseline_run_id")
        drop = parsed.get("max_pass_rate_drop")
        delta = comparison.get("pass_rate_delta")
        if drop is not None and delta is not None and float(delta) < -float(drop) - 1e-12:
            reasons.append(
                f"pass_rate_delta {float(delta):.4f} exceeds max_pass_rate_drop {float(drop):.4f}"
            )
        score_drop = parsed.get("max_score_drop")
        score_delta = comparison.get("avg_score_delta")
        if (
            score_drop is not None
            and score_delta is not None
            and float(score_delta) < -float(score_drop) - 1e-12
        ):
            reasons.append(
                f"avg_score_delta {float(score_delta):.4f} exceeds max_score_drop {float(score_drop):.4f}"
            )
        cost_ratio_limit = parsed.get("max_cost_increase_ratio")
        cost_ratio = comparison.get("cost_increase_ratio")
        if cost_ratio_limit is not None and comparison.get("cost_increased_from_zero"):
            reasons.append(
                "cost increased from a zero baseline and exceeds "
                f"max_cost_increase_ratio {float(cost_ratio_limit):.4f}"
            )
        elif (
            cost_ratio_limit is not None
            and cost_ratio is not None
            and float(cost_ratio) > float(cost_ratio_limit) + 1e-12
        ):
            reasons.append(
                f"cost_increase_ratio {float(cost_ratio):.4f} exceeds "
                f"max_cost_increase_ratio {float(cost_ratio_limit):.4f}"
            )
    payload["reasons"] = reasons
    passed = not reasons
    payload["regression_gate_passed"] = passed
    return passed, payload


def normalize_graders(graders: Optional[Sequence[Any]]) -> List[Dict[str, Any]]:
    if graders is None:
        return []
    if not isinstance(graders, (list, tuple)):
        raise EvalError("graders must be a list")
    if len(graders) > MAX_GRADERS:
        raise EvalError(f"graders cannot exceed {MAX_GRADERS} entries")
    return [_normalize_grader(item, index=index) for index, item in enumerate(graders)]


def normalize_thresholds(thresholds: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if thresholds is None:
        return {}
    if not isinstance(thresholds, Mapping):
        raise EvalError("thresholds must be an object")
    parsed: Dict[str, Any] = {}
    for key, raw in thresholds.items():
        name = str(key)
        if name not in THRESHOLD_KEYS:
            raise EvalError(
                "thresholds keys must be min_pass_rate, max_pass_rate_drop, "
                "max_score_drop, or max_cost_increase_ratio"
            )
        if raw is None or raw == "":
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise EvalError(f"{name} must be a number") from exc
        if name == "max_cost_increase_ratio":
            if value <= 0:
                raise EvalError("max_cost_increase_ratio must be > 0")
        elif value < 0:
            raise EvalError(f"{name} must be >= 0")
        if name in {"min_pass_rate", "max_pass_rate_drop", "max_score_drop"} and value > 1:
            raise EvalError(f"{name} must be <= 1")
        parsed[name] = value
    encoded = dumps(parsed)
    if len(encoded) > MAX_JSON_CHARS:
        raise EvalError("thresholds payload is too large")
    return parsed


async def grade_output(
    output: str,
    graders: Sequence[Mapping[str, Any]],
    *,
    tools: Optional[Sequence[str]] = None,
    latency_ms: int = 0,
    cost_usd: float = 0.0,
    expected_output: Optional[str] = None,
    goal: str = "",
    llm: Any = None,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for spec in graders:
        results.append(
            await _apply_grader(
                spec,
                output=output or "",
                tools=list(tools or []),
                latency_ms=int(latency_ms or 0),
                cost_usd=float(cost_usd or 0.0),
                expected_output=expected_output,
                goal=goal,
                llm=llm,
            )
        )
    return results


def scrub_eval_payload(tenant_id: str, payload: Any) -> Any:
    """Outbound DLP scrub for eval API responses and stored import rows."""
    try:
        from proagent_os.harness.dlp import MODE_REDACT, load_policy, scrub_value
    except Exception:
        logger.exception("dlp import failed tenant_id=%s", tenant_id)
        return payload
    policy = load_policy(tenant_id)
    if not policy.enabled:
        return payload
    scrubbed, _result = scrub_value(
        payload,
        policy=policy,
        tenant_id=tenant_id,
        mode=MODE_REDACT,
        surface="",
        force_redact=True,
    )
    return scrubbed


async def _run_one_case(
    tenant_id: str,
    suite: Mapping[str, Any],
    case: Mapping[str, Any],
    *,
    run_id: str,
    db: Any,
) -> Dict[str, Any]:
    from proagent_os.services import get_services

    started = time.perf_counter()
    task_id = None
    output = ""
    tools: List[str] = []
    error = None
    status = ""
    try:
        result = await get_services().orchestrator.run_task(
            tenant_id,
            str(case.get("goal") or ""),
            bypass_cache=True,
        )
        task_id = str(result.get("task_id") or "") or None
        raw_result = result.get("result")
        output = raw_result if isinstance(raw_result, str) else str(raw_result or "")
        tools = tool_trajectory(result.get("trace") or [])
        status = str(result.get("status") or "")
        if status and status not in {"completed", "awaiting_human"}:
            error = f"task status {status}"
    except Exception as exc:
        error = str(exc) or exc.__class__.__name__
        logger.exception(
            "eval case run failed tenant_id=%s run_id=%s case_id=%s",
            tenant_id,
            run_id,
            case.get("id"),
        )
    latency_ms = int(round((time.perf_counter() - started) * 1000))
    tokens, cost_usd = _task_usage(tenant_id, task_id, db=db)
    graders = _graders_for_case(suite, case)
    grader_results: List[Dict[str, Any]] = []
    if error:
        grader_results = [
            {
                "type": "run",
                "passed": False,
                "score": 0.0,
                "reason": error,
            }
        ]
        passed = False
        score = 0.0
    else:
        grader_results = await grade_output(
            output,
            graders,
            tools=tools,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            expected_output=case.get("expected_output"),
            goal=str(case.get("goal") or ""),
        )
        passed = all(bool(item.get("passed")) for item in grader_results) if grader_results else bool(output.strip())
        if grader_results:
            score = round(
                sum(float(item.get("score") or 0.0) for item in grader_results)
                / len(grader_results),
                6,
            )
        else:
            score = 1.0 if passed else 0.0
    preview = output[:MAX_OUTPUT_PREVIEW]
    row = {
        "id": new_id("ecr"),
        "run_id": run_id,
        "case_id": str(case.get("id") or ""),
        "tenant_id": tenant_id,
        "task_id": task_id,
        "passed": 1 if passed else 0,
        "score": score,
        "grader_results_json": dumps(grader_results),
        "output_preview": preview,
        "latency_ms": latency_ms,
        "tokens": tokens,
        "cost_usd": cost_usd,
        "error": error,
        "created_at": utcnow(),
    }
    db.insert("eval_case_results", row)
    public = _public_case_result(row)
    public["tools"] = tools
    return public


def _graders_for_case(
    suite: Mapping[str, Any], case: Mapping[str, Any]
) -> List[Dict[str, Any]]:
    graders = list(suite.get("graders") or [])
    assertions = list(case.get("assertions") or [])
    combined = graders + assertions
    types = {str(item.get("type") or "") for item in combined}
    expected_output = case.get("expected_output")
    if expected_output and not types.intersection(
        {"contains", "exact_match", "regex", "json_schema", "llm_judge"}
    ):
        combined.append({"type": "contains", "value": str(expected_output)})
    expected_tools = list(case.get("expected_tools") or [])
    covered_tools = {
        str(item.get("tool") or item.get("value") or "").strip()
        for item in combined
        if str(item.get("type") or "") == "tool_called"
    }
    for name in expected_tools:
        tool_name = str(name or "").strip()
        if tool_name and tool_name not in covered_tools:
            combined.append({"type": "tool_called", "tool": tool_name})
            covered_tools.add(tool_name)
    return combined


async def _apply_grader(
    spec: Mapping[str, Any],
    *,
    output: str,
    tools: Sequence[str],
    latency_ms: int,
    cost_usd: float,
    expected_output: Optional[str],
    goal: str,
    llm: Any,
) -> Dict[str, Any]:
    kind = str(spec.get("type") or "")
    if kind == "contains":
        needle = _grader_text(spec, expected_output)
        haystack, target = _maybe_case(output, needle, spec)
        passed = bool(target) and target in haystack
        return _grader_result(kind, passed, "found" if passed else "substring not found")
    if kind == "not_contains":
        needle = _grader_text(spec, expected_output)
        haystack, target = _maybe_case(output, needle, spec)
        passed = (not target) or target not in haystack
        return _grader_result(kind, passed, "absent" if passed else "forbidden substring found")
    if kind == "regex":
        pattern = str(spec.get("pattern") or spec.get("value") or "")
        compiled = _compile_safe_regex(pattern, case_sensitive=bool(spec.get("case_sensitive")))
        haystack = output[:MAX_REGEX_HAYSTACK]
        try:
            matched = await asyncio.wait_for(
                asyncio.to_thread(compiled.search, haystack),
                timeout=REGEX_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            return _grader_result(kind, False, "regex timed out")
        passed = matched is not None
        return _grader_result(kind, passed, "matched" if passed else "pattern did not match")
    if kind == "exact_match":
        expected = _grader_text(spec, expected_output)
        left, right = _maybe_case(output.strip(), expected.strip(), spec)
        passed = left == right
        return _grader_result(kind, passed, "exact match" if passed else "output differed")
    if kind == "json_schema":
        schema = spec.get("schema")
        if not isinstance(schema, dict):
            raise EvalError("json_schema grader requires a schema object")
        parsed = parse_and_validate(output, schema)
        return _grader_result(
            kind,
            parsed.ok,
            "schema valid" if parsed.ok else parsed.error_message(),
        )
    if kind == "tool_called":
        name = str(spec.get("tool") or spec.get("value") or "").strip()
        passed = bool(name) and name in tools
        return _grader_result(kind, passed, "called" if passed else f"tool {name} was not called")
    if kind == "tool_not_called":
        name = str(spec.get("tool") or spec.get("value") or "").strip()
        passed = bool(name) and name not in tools
        return _grader_result(
            kind, passed, "not called" if passed else f"tool {name} was called"
        )
    if kind == "max_latency_ms":
        limit = float(spec.get("value") if spec.get("value") is not None else spec.get("max_latency_ms") or 0)
        passed = latency_ms <= limit
        return _grader_result(
            kind,
            passed,
            f"latency {latency_ms}ms <= {limit}ms" if passed else f"latency {latency_ms}ms > {limit}ms",
        )
    if kind == "max_cost_usd":
        limit = float(spec.get("value") if spec.get("value") is not None else spec.get("max_cost_usd") or 0)
        passed = cost_usd <= limit + 1e-12
        return _grader_result(
            kind,
            passed,
            f"cost {cost_usd} <= {limit}" if passed else f"cost {cost_usd} > {limit}",
        )
    if kind == "llm_judge":
        verdict = await _run_llm_judge(
            output=output,
            rubric=str(spec.get("rubric") or spec.get("value") or ""),
            goal=goal,
            min_score=float(spec.get("min_score") if spec.get("min_score") is not None else DEFAULT_JUDGE_MIN_SCORE),
            llm=llm,
        )
        return {
            "type": kind,
            "passed": bool(verdict["passed"]),
            "score": float(verdict["score"]),
            "reason": str(verdict["reason"]),
        }
    raise EvalError(f"unknown grader type: {kind}")


async def _run_llm_judge(
    *,
    output: str,
    rubric: str,
    goal: str,
    min_score: float,
    llm: Any = None,
) -> Dict[str, Any]:
    from proagent_os.config import get_settings
    from proagent_os.llm.base import LLMMessage
    from proagent_os.llm.factory import get_llm
    from proagent_os.llm.router import get_llm_router

    client = llm
    if client is None:
        router = None
        try:
            router = get_llm_router()
        except Exception:
            router = None
        if router is not None:
            client = router.for_role("judge")
        else:
            client = get_llm()

    user = json.dumps(
        {
            "goal": (goal or "")[:2000],
            "rubric": (rubric or "")[:2000],
            "output": (output or "")[:4000],
        },
        ensure_ascii=False,
    )
    try:
        response = await client.chat(
            [
                LLMMessage(role="system", content=EVAL_JUDGE_SYSTEM),
                LLMMessage(role="user", content=user),
            ],
            temperature=0.0,
            max_tokens=400,
        )
        parsed = _parse_judge_payload(response.content or "")
    except Exception as exc:
        logger.exception("eval llm_judge failed")
        provider = str(get_settings().llm_provider or "mock").strip().lower()
        if provider == "mock":
            return _mock_llm_judge(output, rubric, min_score=min_score)
        return {
            "score": 0.0,
            "passed": False,
            "reason": f"judge failed: {exc.__class__.__name__}",
        }
    score = max(0.0, min(1.0, float(parsed.get("score") or 0.0)))
    passed = bool(parsed.get("passed")) and score + 1e-12 >= min_score
    if "passed" not in parsed:
        passed = score + 1e-12 >= min_score
    return {
        "score": round(score, 6),
        "passed": passed,
        "reason": str(parsed.get("reason") or parsed.get("rationale") or ""),
    }


def _mock_llm_judge(output: str, rubric: str, *, min_score: float) -> Dict[str, Any]:
    text = (output or "").strip()
    rubric_text = (rubric or "").lower()
    fail = (not text) or ("fail" in rubric_text and "must fail" in rubric_text)
    if fail:
        return {
            "score": 0.0,
            "passed": False,
            "reason": MOCK_EVAL_JUDGE_FAIL_REASON,
        }
    score = 1.0
    return {
        "score": score,
        "passed": score + 1e-12 >= min_score,
        "reason": MOCK_EVAL_JUDGE_PASS_REASON,
    }


def _parse_judge_payload(text: str) -> Dict[str, Any]:
    blob = (text or "").strip()
    if blob.startswith("```"):
        blob = re.sub(r"^```(?:json)?\s*", "", blob)
        blob = re.sub(r"\s*```$", "", blob)
    data = json.loads(blob)
    if not isinstance(data, dict):
        raise EvalError("judge response must be a JSON object")
    return data


def _normalize_grader(item: Any, *, index: int) -> Dict[str, Any]:
    if not isinstance(item, Mapping):
        raise EvalError(f"graders[{index}] must be an object")
    kind = str(item.get("type") or "").strip()
    if kind not in GRADER_TYPES:
        raise EvalError(f"graders[{index}] has unknown type")
    spec = dict(item)
    spec["type"] = kind
    if kind in {"contains", "not_contains", "exact_match"}:
        if spec.get("value") is None and spec.get("text") is None:
            # Value may come from the case expected_output at grade time.
            pass
        spec["case_sensitive"] = bool(spec.get("case_sensitive", False))
    if kind == "regex":
        pattern = str(spec.get("pattern") or spec.get("value") or "")
        _compile_safe_regex(pattern, case_sensitive=bool(spec.get("case_sensitive")))
        spec["pattern"] = pattern
        spec["case_sensitive"] = bool(spec.get("case_sensitive", False))
    if kind == "json_schema":
        schema = spec.get("schema")
        try:
            spec["schema"] = validate_output_schema(schema)
        except OutputSchemaError as exc:
            raise EvalError(str(exc)) from exc
    if kind in {"tool_called", "tool_not_called"}:
        name = str(spec.get("tool") or spec.get("value") or "").strip()
        if not name:
            raise EvalError(f"{kind} requires tool")
        spec["tool"] = name
    if kind in {"max_latency_ms", "max_cost_usd"}:
        raw = spec.get("value")
        if raw is None:
            raw = spec.get(kind)
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise EvalError(f"{kind} requires a numeric value") from exc
        if value < 0:
            raise EvalError(f"{kind} must be >= 0")
        spec["value"] = value
    if kind == "llm_judge":
        spec["rubric"] = str(spec.get("rubric") or spec.get("value") or "")
        if spec.get("min_score") is not None:
            try:
                min_score = float(spec["min_score"])
            except (TypeError, ValueError) as exc:
                raise EvalError("llm_judge min_score must be a number") from exc
            if min_score < 0 or min_score > 1:
                raise EvalError("llm_judge min_score must be between 0 and 1")
            spec["min_score"] = min_score
    encoded = dumps(spec)
    if len(encoded) > MAX_JSON_CHARS:
        raise EvalError(f"graders[{index}] is too large")
    return spec


def _compile_safe_regex(pattern: str, *, case_sensitive: bool = False) -> re.Pattern[str]:
    text = str(pattern or "")
    if not text:
        raise EvalError("regex pattern is required")
    if len(text) > MAX_REGEX_PATTERN:
        raise EvalError(f"regex pattern must be at most {MAX_REGEX_PATTERN} characters")
    if _NESTED_QUANTIFIER_RE.search(text) or _BACKREF_RE.search(text):
        raise EvalError("regex pattern is not allowed")
    try:
        from proagent_os.harness.dlp import _custom_pattern_unsafe

        if _custom_pattern_unsafe(text):
            raise EvalError("regex pattern is not allowed")
    except EvalError:
        raise
    except Exception:
        pass
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        return re.compile(text, flags)
    except re.error as exc:
        raise EvalError("regex pattern is invalid") from exc


def _grader_text(spec: Mapping[str, Any], expected_output: Optional[str]) -> str:
    if spec.get("value") is not None:
        return str(spec.get("value"))
    if spec.get("text") is not None:
        return str(spec.get("text"))
    return "" if expected_output is None else str(expected_output)


def _maybe_case(left: str, right: str, spec: Mapping[str, Any]) -> Tuple[str, str]:
    if spec.get("case_sensitive"):
        return left, right
    return left.lower(), right.lower()


def _grader_result(kind: str, passed: bool, reason: str) -> Dict[str, Any]:
    return {
        "type": kind,
        "passed": bool(passed),
        "score": 1.0 if passed else 0.0,
        "reason": reason,
    }


def _quota_skipped_result(
    tenant_id: str,
    case: Mapping[str, Any],
    *,
    run_id: str,
    error: str,
    db: Any,
) -> Dict[str, Any]:
    row = {
        "id": new_id("ecr"),
        "run_id": run_id,
        "case_id": str(case.get("id") or ""),
        "tenant_id": tenant_id,
        "task_id": None,
        "passed": 0,
        "score": 0.0,
        "grader_results_json": dumps(
            [{"type": "quota", "passed": False, "score": 0.0, "reason": error}]
        ),
        "output_preview": "",
        "latency_ms": 0,
        "tokens": 0,
        "cost_usd": 0.0,
        "error": error,
        "created_at": utcnow(),
    }
    db.insert("eval_case_results", row)
    return _public_case_result(row)


def _aggregate_results(results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    passed = sum(1 for item in results if item.get("passed"))
    failed = total - passed
    scores = [float(item.get("score") or 0.0) for item in results]
    latencies = [float(item.get("latency_ms") or 0.0) for item in results]
    tokens = sum(int(item.get("tokens") or 0) for item in results)
    cost = sum(float(item.get("cost_usd") or 0.0) for item in results)
    return {
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": failed,
        "pass_rate": round((passed / total) if total else 0.0, 6),
        "avg_score": round((sum(scores) / total) if total else 0.0, 6),
        "avg_latency_ms": round((sum(latencies) / total) if total else 0.0, 3),
        "total_tokens": tokens,
        "total_cost_usd": round(cost, 8),
    }


def _task_usage(tenant_id: str, task_id: Optional[str], *, db: Any) -> Tuple[int, float]:
    if not task_id:
        return 0, 0.0
    row = db.fetchone(
        "SELECT COALESCE(SUM(total_tokens), 0) AS tokens, "
        "COALESCE(SUM(cost_usd), 0) AS cost_usd "
        "FROM tenant_usage_ledger WHERE tenant_id=? AND task_id=?",
        (tenant_id, task_id),
    )
    if not row:
        return 0, 0.0
    return int(row.get("tokens") or 0), float(row.get("cost_usd") or 0.0)


def _scrub_stored_case(tenant_id: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
    scrubbed = scrub_eval_payload(tenant_id, dict(payload))
    return scrubbed if isinstance(scrubbed, dict) else dict(payload)


def _public_suite(row: Mapping[str, Any]) -> Dict[str, Any]:
    graders = loads(str(row.get("graders_json") or "[]"), [])
    thresholds = loads(str(row.get("thresholds_json") or "{}"), {})
    return {
        "id": str(row.get("id") or ""),
        "tenant_id": str(row.get("tenant_id") or ""),
        "name": str(row.get("name") or ""),
        "description": str(row.get("description") or ""),
        "prompt_key": str(row.get("prompt_key") or ""),
        "graders": graders if isinstance(graders, list) else [],
        "thresholds": thresholds if isinstance(thresholds, dict) else {},
        "created_at": str(row.get("created_at") or ""),
        "updated_at": str(row.get("updated_at") or ""),
    }


def _public_case(row: Mapping[str, Any]) -> Dict[str, Any]:
    tools = loads(str(row.get("expected_tools_json") or "[]"), [])
    assertions = loads(str(row.get("assertions_json") or "[]"), [])
    metadata = loads(str(row.get("metadata_json") or "{}"), {})
    expected = row.get("expected_output")
    source = row.get("source_task_id")
    return {
        "id": str(row.get("id") or ""),
        "suite_id": str(row.get("suite_id") or ""),
        "tenant_id": str(row.get("tenant_id") or ""),
        "goal": str(row.get("goal") or ""),
        "expected_output": None if expected is None else str(expected),
        "expected_tools": tools if isinstance(tools, list) else [],
        "assertions": assertions if isinstance(assertions, list) else [],
        "metadata": metadata if isinstance(metadata, dict) else {},
        "source_task_id": None if not source else str(source),
        "created_at": str(row.get("created_at") or ""),
    }


def _public_run(row: Mapping[str, Any]) -> Dict[str, Any]:
    summary = loads(str(row.get("regression_summary_json") or "{}"), {})
    gate = row.get("regression_gate_passed")
    version = row.get("prompt_version")
    baseline = row.get("baseline_run_id")
    completed = row.get("completed_at")
    return {
        "id": str(row.get("id") or ""),
        "suite_id": str(row.get("suite_id") or ""),
        "tenant_id": str(row.get("tenant_id") or ""),
        "status": str(row.get("status") or ""),
        "prompt_key": str(row.get("prompt_key") or ""),
        "prompt_version": None if version is None else int(version),
        "baseline_run_id": None if not baseline else str(baseline),
        "total_cases": int(row.get("total_cases") or 0),
        "passed_cases": int(row.get("passed_cases") or 0),
        "failed_cases": int(row.get("failed_cases") or 0),
        "pass_rate": _as_float(row.get("pass_rate")),
        "avg_score": _as_float(row.get("avg_score")),
        "avg_latency_ms": _as_float(row.get("avg_latency_ms")),
        "total_tokens": int(row.get("total_tokens") or 0),
        "total_cost_usd": _as_float(row.get("total_cost_usd")),
        "regression_gate_passed": None if gate is None else bool(int(gate)),
        "regression_summary": summary if isinstance(summary, dict) else {},
        "created_at": str(row.get("created_at") or ""),
        "completed_at": None if not completed else str(completed),
    }


def _public_case_result(row: Mapping[str, Any]) -> Dict[str, Any]:
    graders = loads(str(row.get("grader_results_json") or "[]"), [])
    error = row.get("error")
    task_id = row.get("task_id")
    return {
        "id": str(row.get("id") or ""),
        "run_id": str(row.get("run_id") or ""),
        "case_id": str(row.get("case_id") or ""),
        "tenant_id": str(row.get("tenant_id") or ""),
        "task_id": None if not task_id else str(task_id),
        "passed": bool(int(row.get("passed") or 0)),
        "score": _as_float(row.get("score")),
        "grader_results": graders if isinstance(graders, list) else [],
        "output_preview": str(row.get("output_preview") or ""),
        "latency_ms": int(row.get("latency_ms") or 0),
        "tokens": int(row.get("tokens") or 0),
        "cost_usd": _as_float(row.get("cost_usd")),
        "error": None if error is None or error == "" else str(error),
        "created_at": str(row.get("created_at") or ""),
    }


def _require_tenant_id(tenant_id: str) -> str:
    owner = str(tenant_id or "").strip()
    if not owner:
        raise EvalError("tenant_id is required")
    return owner


def _require_suite(tenant_id: str, suite_id: str, *, db: Any = None) -> Dict[str, Any]:
    store = db if db is not None else get_db()
    owner = _require_tenant_id(tenant_id)
    sid = str(suite_id or "").strip()
    if not sid:
        raise EvalNotFound(suite_id)
    row = store.fetchone(
        "SELECT * FROM eval_suites WHERE id=? AND tenant_id=?",
        (sid, owner),
    )
    if row is None:
        raise EvalNotFound(sid)
    return row


def _require_case(
    tenant_id: str, suite_id: str, case_id: str, *, db: Any = None
) -> Dict[str, Any]:
    store = db if db is not None else get_db()
    suite = _require_suite(tenant_id, suite_id, db=store)
    cid = str(case_id or "").strip()
    row = store.fetchone(
        "SELECT * FROM eval_cases WHERE id=? AND suite_id=? AND tenant_id=?",
        (cid, str(suite["id"]), str(suite["tenant_id"])),
    )
    if row is None:
        raise EvalNotFound(cid)
    return row


def _require_run(tenant_id: str, run_id: str, *, db: Any = None) -> Dict[str, Any]:
    store = db if db is not None else get_db()
    owner = _require_tenant_id(tenant_id)
    rid = str(run_id or "").strip()
    row = store.fetchone(
        "SELECT * FROM eval_runs WHERE id=? AND tenant_id=?",
        (rid, owner),
    )
    if row is None:
        raise EvalNotFound(rid)
    return row


def _load_result_rows(store: Any, run_id: str, tenant_id: str) -> List[Dict[str, Any]]:
    return store.fetchall(
        "SELECT case_id, passed, score FROM eval_case_results WHERE run_id=? AND tenant_id=?",
        (run_id, tenant_id),
    )


def _result_pass_map(rows: Sequence[Mapping[str, Any]]) -> Dict[str, bool]:
    mapped: Dict[str, bool] = {}
    for row in rows:
        case_id = str(row.get("case_id") or "")
        if not case_id:
            continue
        mapped[case_id] = bool(row.get("passed"))
    return mapped


def _validate_suite_name(name: Any) -> str:
    text = "" if name is None else str(name).strip()
    if not text:
        raise EvalError("name is required")
    if len(text) > MAX_NAME_CHARS or not SUITE_NAME_RE.fullmatch(text):
        raise EvalError("name must match [a-zA-Z0-9._ -]{1,80}")
    return text


def _validate_description(description: Any) -> str:
    text = "" if description is None else str(description)
    if len(text) > MAX_DESCRIPTION_CHARS:
        raise EvalError(f"description must be at most {MAX_DESCRIPTION_CHARS} characters")
    return text


def _validate_optional_prompt_key(prompt_key: Any) -> str:
    text = "" if prompt_key is None else str(prompt_key).strip()
    if not text:
        return ""
    try:
        return validate_prompt_name(text)
    except PromptRegistryError as exc:
        raise EvalError(str(exc)) from exc


def _validate_optional_prompt_version(version: Any) -> Optional[int]:
    if version is None or version == "":
        return None
    try:
        value = int(version)
    except (TypeError, ValueError) as exc:
        raise EvalError("prompt_version must be an integer") from exc
    if value < 1:
        raise EvalError("prompt_version must be >= 1")
    return value


def _validate_goal(goal: Any) -> str:
    text = "" if goal is None else str(goal).strip()
    if not text:
        raise EvalError("goal is required")
    if len(text) > MAX_GOAL_CHARS:
        raise EvalError(f"goal must be at most {MAX_GOAL_CHARS} characters")
    return text


def _validate_expected_output(expected_output: Any) -> Optional[str]:
    if expected_output is None:
        return None
    text = str(expected_output)
    if not text.strip():
        return None
    if len(text) > MAX_EXPECTED_OUTPUT_CHARS:
        raise EvalError(
            f"expected_output must be at most {MAX_EXPECTED_OUTPUT_CHARS} characters"
        )
    return text


def _validate_expected_tools(expected_tools: Optional[Sequence[Any]]) -> List[str]:
    if expected_tools is None:
        return []
    if not isinstance(expected_tools, (list, tuple)):
        raise EvalError("expected_tools must be a list")
    names: List[str] = []
    seen = set()
    for item in expected_tools:
        name = str(item or "").strip()
        if not name:
            continue
        if name in seen:
            continue
        seen.add(name)
        names.append(name)
    return names


def _validate_metadata(metadata: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise EvalError("metadata must be an object")
    payload = dict(metadata)
    encoded = dumps(payload)
    if len(encoded) > MAX_JSON_CHARS:
        raise EvalError("metadata is too large")
    return payload


def _as_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _audit(
    tenant_id: str,
    event_type: str,
    *,
    actor: str = "",
    role: str = "",
    auth_method: str = "",
    details: Optional[Mapping[str, Any]] = None,
    db: Any = None,
) -> None:
    try:
        record_audit_event(
            tenant_id,
            event_type,
            actor=str(actor or ""),
            role=str(role or ""),
            auth_method=str(auth_method or ""),
            details=dict(details or {}),
            db=db,
        )
    except Exception:
        logger.exception(
            "eval audit failed event_type=%s tenant_id=%s", event_type, tenant_id
        )
