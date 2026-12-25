"""``proagent`` command-line interface. Stdlib argparse, zero extra dependencies."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence, TextIO

from proagent_os import __version__
from proagent_os.client import (
    DEFAULT_TIMEOUT,
    ProAgentAPIError,
    ProAgentClient,
    ProAgentError,
)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = 2


class CliConfigError(ProAgentError):
    """Missing API key or other required CLI configuration."""


def _eprint(message: str, *, file: Optional[TextIO] = None) -> None:
    print(message, file=file or sys.stderr)


def _read_text_file(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _parse_json_object(raw: Optional[str], *, flag: str) -> Any:
    if raw is None or raw == "":
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CliConfigError(f"{flag} is not valid JSON: {exc.msg}") from None


def _dump(payload: Any, *, as_json: bool) -> None:
    if as_json or isinstance(payload, (dict, list)):
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        return
    if payload is None:
        return
    print(payload)


def _require_api_key(args: argparse.Namespace) -> str:
    key = (getattr(args, "api_key", None) or os.environ.get("PROAGENT_API_KEY") or "").strip()
    if not key:
        raise CliConfigError(
            "missing API key: pass --api-key or set PROAGENT_API_KEY"
        )
    return key


def _client_from_args(args: argparse.Namespace) -> ProAgentClient:
    api_key = None
    if getattr(args, "command", None) != "version":
        api_key = _require_api_key(args)
    base_url = getattr(args, "base_url", None) or os.environ.get("PROAGENT_BASE_URL")
    timeout_value = getattr(args, "timeout", None)
    timeout = float(timeout_value if timeout_value is not None else DEFAULT_TIMEOUT)
    return ProAgentClient(base_url=base_url, api_key=api_key, timeout=timeout)


def _add_global_flags(parser: argparse.ArgumentParser, *, suppress_defaults: bool = False) -> None:
    default = argparse.SUPPRESS if suppress_defaults else None
    json_default = argparse.SUPPRESS if suppress_defaults else False
    parser.add_argument(
        "--base-url",
        default=default,
        help="API base URL (default: PROAGENT_BASE_URL or http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--api-key",
        default=default,
        help="Tenant API key (default: PROAGENT_API_KEY)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=default,
        help="HTTP timeout in seconds (default: 30)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=json_default,
        help="Print machine-readable JSON",
    )


def build_parser() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    _add_global_flags(parent, suppress_defaults=True)

    parser = argparse.ArgumentParser(
        prog="proagent",
        description="ProAgent OS command-line client",
    )
    _add_global_flags(parser)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", parents=[parent], help="Print the package version")
    sub.add_parser("health", parents=[parent], help="GET /health")
    sub.add_parser("usage", parents=[parent], help="GET /api/v1/usage")

    tasks = sub.add_parser("tasks", parents=[parent], help="Task commands")
    tasks_sub = tasks.add_subparsers(dest="tasks_cmd", required=True)

    run = tasks_sub.add_parser("run", parents=[parent], help="Create a task")
    run.add_argument("goal")
    run.add_argument("--session", dest="session_id", default=None)
    run.add_argument("--background", action="store_true")
    run.add_argument("--bypass-cache", action="store_true")
    run.add_argument("--idempotency-key", default=None)
    run.add_argument("--context-json", default=None)
    run.add_argument("--stream", action="store_true")

    get_task = tasks_sub.add_parser("get", parents=[parent], help="Get a task")
    get_task.add_argument("task_id")

    tasks_sub.add_parser("list", parents=[parent], help="List tasks")

    decide = tasks_sub.add_parser("decide", parents=[parent], help="Approve or reject HITL")
    decide.add_argument("task_id")
    decide_group = decide.add_mutually_exclusive_group(required=True)
    decide_group.add_argument("--approve", action="store_true")
    decide_group.add_argument("--reject", action="store_true")
    decide.add_argument("--reason", default=None)

    cancel = tasks_sub.add_parser("cancel", parents=[parent], help="Cancel a task")
    cancel.add_argument("task_id")
    cancel.add_argument("--reason", default="")

    evals = sub.add_parser("evals", parents=[parent], help="Eval commands")
    evals_sub = evals.add_subparsers(dest="evals_cmd", required=True)

    suites = evals_sub.add_parser("suites", parents=[parent], help="Eval suites")
    suites_sub = suites.add_subparsers(dest="suites_cmd", required=True)
    suites_sub.add_parser("list", parents=[parent], help="List suites")
    suite_create = suites_sub.add_parser("create", parents=[parent], help="Create a suite")
    suite_create.add_argument("name")
    suite_get = suites_sub.add_parser("get", parents=[parent], help="Get a suite")
    suite_get.add_argument("suite_id")
    suite_delete = suites_sub.add_parser("delete", parents=[parent], help="Delete a suite")
    suite_delete.add_argument("suite_id")

    eval_run = evals_sub.add_parser("run", parents=[parent], help="Run a suite")
    eval_run.add_argument("suite_id")
    eval_run.add_argument("--prompt-version", type=int, default=None)
    eval_run.add_argument("--baseline-run-id", default=None)
    eval_run.add_argument("--fail-on-regression", action="store_true")

    eval_compare = evals_sub.add_parser("compare", parents=[parent], help="Compare two runs")
    eval_compare.add_argument("run_id")
    eval_compare.add_argument("baseline_run_id")
    eval_compare.add_argument("--fail-on-regression", action="store_true")

    prompts = sub.add_parser("prompts", parents=[parent], help="Prompt registry")
    prompts_sub = prompts.add_subparsers(dest="prompts_cmd", required=True)
    prompts_sub.add_parser("list", parents=[parent], help="List prompts")
    versions = prompts_sub.add_parser("versions", parents=[parent], help="List versions")
    versions.add_argument("name")
    push = prompts_sub.add_parser("push", parents=[parent], help="Create a prompt version")
    push.add_argument("name")
    template = push.add_mutually_exclusive_group(required=True)
    template.add_argument("--template", default=None)
    template.add_argument("--template-file", default=None)
    push.add_argument("--activate", action="store_true")
    promote = prompts_sub.add_parser("promote", parents=[parent], help="Promote a version")
    promote.add_argument("name")
    promote.add_argument("version", type=int)
    rollback = prompts_sub.add_parser("rollback", parents=[parent], help="Rollback a prompt")
    rollback.add_argument("name")
    rollback.add_argument("--version", type=int, default=None)
    canary = prompts_sub.add_parser("canary", parents=[parent], help="Set canary rollout")
    canary.add_argument("name")
    canary.add_argument("version", type=int)
    canary.add_argument("percent", type=int)

    kb = sub.add_parser("kb", parents=[parent], help="Knowledge base")
    kb_sub = kb.add_subparsers(dest="kb_cmd", required=True)
    kb_sub.add_parser("list", parents=[parent], help="List documents")
    ingest_text = kb_sub.add_parser("ingest-text", parents=[parent], help="Ingest text")
    ingest_text.add_argument("--source", required=True)
    ingest_text.add_argument("--title", required=True)
    content = ingest_text.add_mutually_exclusive_group(required=True)
    content.add_argument("--content", default=None)
    content.add_argument("--content-file", default=None)
    ingest_file = kb_sub.add_parser("ingest-file", parents=[parent], help="Ingest a file")
    ingest_file.add_argument("path")
    search = kb_sub.add_parser("search", parents=[parent], help="Search the KB")
    search.add_argument("query")
    search.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default=None)
    search.add_argument("--top-k", type=int, default=5)

    cache = sub.add_parser("cache", parents=[parent], help="Response cache")
    cache_sub = cache.add_subparsers(dest="cache_cmd", required=True)
    cache_sub.add_parser("policy", parents=[parent], help="Show cache policy")
    cache_sub.add_parser("stats", parents=[parent], help="Show cache stats")
    invalidate = cache_sub.add_parser("invalidate", parents=[parent], help="Invalidate cache")
    invalidate.add_argument("--namespace", default=None)
    invalidate.add_argument("--scope-key", default=None)

    return parser


def _regression_failed_run(run: Any, *, baseline_supplied: bool) -> bool:
    if not isinstance(run, dict):
        return True
    gate = run.get("regression_gate_passed")
    if gate is False:
        return True
    # Honor an explicit server gate, including suites whose min_pass_rate
    # allows some failed cases. Fallbacks apply only when the gate is absent.
    if gate is True:
        return False
    if baseline_supplied:
        return False
    if run.get("passed") is False:
        return True
    pass_rate = run.get("pass_rate")
    summary = run.get("regression_summary") if isinstance(run.get("regression_summary"), dict) else {}
    thresholds = summary.get("thresholds") if isinstance(summary, dict) else None
    if (
        isinstance(thresholds, dict)
        and thresholds.get("min_pass_rate") is not None
        and pass_rate is not None
        and float(pass_rate) + 1e-12 < float(thresholds["min_pass_rate"])
    ):
        return True
    if (
        pass_rate is not None
        and float(pass_rate) < 1.0
        and run.get("failed_cases")
        and not (isinstance(thresholds, dict) and thresholds.get("min_pass_rate") is not None)
    ):
        return True
    return False


def _regression_failed_compare(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return True
    if payload.get("regression_gate_passed") is False:
        return True
    reasons = payload.get("reasons") or []
    if reasons:
        return True
    if payload.get("regressed_case_ids"):
        return True
    delta = payload.get("pass_rate_delta")
    if delta is not None and float(delta) < 0:
        return True
    return False


def _dispatch(args: argparse.Namespace, client: ProAgentClient) -> int:
    as_json = bool(getattr(args, "json", False))
    command = args.command

    if command == "health":
        _dump(client.health(), as_json=as_json)
        return EXIT_OK

    if command == "usage":
        _dump(client.usage.get(), as_json=as_json)
        return EXIT_OK

    if command == "tasks":
        if args.tasks_cmd == "run":
            context = _parse_json_object(args.context_json, flag="--context-json")
            if args.stream:
                events = []
                for event in client.tasks.stream(
                    args.goal,
                    context=context,
                    session_id=args.session_id,
                    bypass_cache=bool(args.bypass_cache),
                ):
                    item = {
                        "event": event.event,
                        "data": event.data,
                        "id": event.id,
                    }
                    events.append(item)
                    if as_json:
                        print(json.dumps(item, ensure_ascii=False, default=str))
                    else:
                        print(f"{event.event}: {json.dumps(event.data, ensure_ascii=False, default=str)}")
                if as_json:
                    # already printed per event
                    pass
                return EXIT_OK
            result = client.tasks.create(
                args.goal,
                context=context,
                session_id=args.session_id,
                background=bool(args.background),
                bypass_cache=bool(args.bypass_cache),
                idempotency_key=args.idempotency_key,
            )
            _dump(result, as_json=as_json)
            return EXIT_OK
        if args.tasks_cmd == "get":
            _dump(client.tasks.get(args.task_id), as_json=as_json)
            return EXIT_OK
        if args.tasks_cmd == "list":
            _dump(client.tasks.list(), as_json=as_json)
            return EXIT_OK
        if args.tasks_cmd == "decide":
            result = client.tasks.decide(
                args.task_id,
                approve=bool(args.approve),
                reject=bool(args.reject),
                reason=args.reason,
            )
            _dump(result, as_json=as_json)
            return EXIT_OK
        if args.tasks_cmd == "cancel":
            _dump(client.tasks.cancel(args.task_id, reason=args.reason or ""), as_json=as_json)
            return EXIT_OK

    if command == "evals":
        if args.evals_cmd == "suites":
            if args.suites_cmd == "list":
                _dump(client.evals.list_suites(), as_json=as_json)
                return EXIT_OK
            if args.suites_cmd == "create":
                _dump(client.evals.create_suite(args.name), as_json=as_json)
                return EXIT_OK
            if args.suites_cmd == "get":
                _dump(client.evals.get_suite(args.suite_id), as_json=as_json)
                return EXIT_OK
            if args.suites_cmd == "delete":
                _dump(client.evals.delete_suite(args.suite_id), as_json=as_json)
                return EXIT_OK
        if args.evals_cmd == "run":
            run = client.evals.run_suite(
                args.suite_id,
                prompt_version=args.prompt_version,
                baseline_run_id=args.baseline_run_id,
            )
            _dump(run, as_json=as_json)
            if args.fail_on_regression and _regression_failed_run(
                run, baseline_supplied=bool(args.baseline_run_id)
            ):
                _eprint("eval regression gate failed")
                return EXIT_ERROR
            return EXIT_OK
        if args.evals_cmd == "compare":
            payload = client.evals.compare_runs(args.run_id, args.baseline_run_id)
            _dump(payload, as_json=as_json)
            if args.fail_on_regression and _regression_failed_compare(payload):
                _eprint("eval regression gate failed")
                return EXIT_ERROR
            return EXIT_OK

    if command == "prompts":
        if args.prompts_cmd == "list":
            _dump(client.prompts.list(), as_json=as_json)
            return EXIT_OK
        if args.prompts_cmd == "versions":
            _dump(client.prompts.list_versions(args.name), as_json=as_json)
            return EXIT_OK
        if args.prompts_cmd == "push":
            template = args.template
            if args.template_file:
                template = _read_text_file(args.template_file)
            _dump(
                client.prompts.create_version(
                    args.name, template or "", activate=bool(args.activate)
                ),
                as_json=as_json,
            )
            return EXIT_OK
        if args.prompts_cmd == "promote":
            _dump(client.prompts.promote(args.name, args.version), as_json=as_json)
            return EXIT_OK
        if args.prompts_cmd == "rollback":
            _dump(client.prompts.rollback(args.name, args.version), as_json=as_json)
            return EXIT_OK
        if args.prompts_cmd == "canary":
            _dump(
                client.prompts.set_canary(args.name, args.version, args.percent),
                as_json=as_json,
            )
            return EXIT_OK

    if command == "kb":
        if args.kb_cmd == "list":
            _dump(client.kb.list_documents(), as_json=as_json)
            return EXIT_OK
        if args.kb_cmd == "ingest-text":
            content = args.content
            if args.content_file:
                content = _read_text_file(args.content_file)
            _dump(
                client.kb.ingest_text(
                    content or "",
                    source=args.source,
                    title=args.title,
                ),
                as_json=as_json,
            )
            return EXIT_OK
        if args.kb_cmd == "ingest-file":
            _dump(client.kb.ingest_file(args.path), as_json=as_json)
            return EXIT_OK
        if args.kb_cmd == "search":
            _dump(
                client.kb.search(args.query, top_k=args.top_k, mode=args.mode),
                as_json=as_json,
            )
            return EXIT_OK

    if command == "cache":
        if args.cache_cmd == "policy":
            _dump(client.cache.get_policy(), as_json=as_json)
            return EXIT_OK
        if args.cache_cmd == "stats":
            _dump(client.cache.stats(), as_json=as_json)
            return EXIT_OK
        if args.cache_cmd == "invalidate":
            _dump(
                client.cache.invalidate(
                    namespace=args.namespace, scope_key=args.scope_key
                ),
                as_json=as_json,
            )
            return EXIT_OK

    raise CliConfigError(f"unknown command: {command}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        if code in (0, None):
            return EXIT_OK
        return EXIT_CONFIG

    if args.command == "version":
        if getattr(args, "json", False):
            print(json.dumps({"version": __version__}))
        else:
            print(__version__)
        return EXIT_OK

    client: Optional[ProAgentClient] = None
    try:
        client = _client_from_args(args)
        return _dispatch(args, client)
    except CliConfigError as exc:
        _eprint(str(exc))
        return EXIT_CONFIG
    except ProAgentAPIError as exc:
        _eprint(str(exc))
        return EXIT_ERROR
    except ProAgentError as exc:
        _eprint(str(exc))
        return EXIT_ERROR
    except OSError as exc:
        _eprint(f"I/O error: {exc}")
        return EXIT_ERROR
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
