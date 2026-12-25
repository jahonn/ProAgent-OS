"""Opt-in structured JSON Schema output for task final answers.

Zero third-party dependencies. Instance checks reuse the stdlib JSON Schema
subset in :mod:`proagent_os.professional.tools.validation`. Request ingress
rejects non-object, oversized, or overly deep schemas before a run starts.

The model may return raw JSON or wrap it in a fenced ```` ```json ```` block.
Invalid output is not treated as success: callers see ``structured_output_valid``
and a sanitized error, plus the raw ``output`` / ``result`` text.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from proagent_os.harness.replay import redact_secrets
from proagent_os.professional.tools.validation import ValidationIssue, validate_json_value

# Ingress caps. A schema that exceeds any of these is HTTP 422.
MAX_SCHEMA_DEPTH = 12
MAX_SCHEMA_BYTES = 32_768
MAX_SCHEMA_NODES = 400
MAX_SCHEMA_STRING = 4_096
MAX_OUTPUT_CHARS = 200_000

SCHEMA_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")
DEFAULT_SCHEMA_NAME = "task_output"

STRUCTURED_OUTPUT_MARKER = "PROAGENT_STRUCTURED_OUTPUT"
STRUCTURED_OUTPUT_REPAIR_MARKER = "PROAGENT_STRUCTURED_OUTPUT_REPAIR"

_JSON_TYPES = frozenset(
    {"object", "array", "string", "integer", "number", "boolean", "null"}
)
_FENCE_RE = re.compile(
    r"```(?:json|JSON)?\s*\n?(.*?)```",
    re.DOTALL,
)
_UNSUPPORTED_INGRESS = frozenset({"$ref", "$dynamicRef", "$recursiveRef"})


class OutputSchemaError(ValueError):
    """Raised when ``output_schema`` fails request-ingress checks."""


@dataclass
class StructuredParseResult:
    ok: bool
    value: Any = None
    error: str = ""
    issues: List[ValidationIssue] = field(default_factory=list)
    extracted: bool = False

    def error_message(self) -> str:
        if self.ok:
            return ""
        if self.error:
            return self.error
        parts = [f"{i.path or '$'}: {i.message}" for i in self.issues]
        return "structured output validation failed: " + "; ".join(parts)


def normalize_schema_name(name: Optional[str]) -> str:
    """Return a safe schema identifier, or raise :class:`OutputSchemaError`."""
    if name is None or name == "":
        return DEFAULT_SCHEMA_NAME
    if not isinstance(name, str):
        raise OutputSchemaError("output_schema_name must be a string")
    text = name.strip()
    if not text:
        return DEFAULT_SCHEMA_NAME
    if not SCHEMA_NAME_RE.match(text):
        raise OutputSchemaError(
            "output_schema_name must be a safe identifier "
            "(letter or underscore, then letters, digits, '_' or '-', max 64)"
        )
    return text


def validate_output_schema(schema: Any) -> Dict[str, Any]:
    """Validate ``output_schema`` at request ingress.

    Returns a shallow copy of the schema dict. Raises :class:`OutputSchemaError`
    with an actionable message on failure.
    """
    if not isinstance(schema, dict):
        raise OutputSchemaError("output_schema must be a JSON Schema object")
    try:
        encoded = json.dumps(schema, ensure_ascii=False, default=str)
    except (TypeError, ValueError) as exc:
        raise OutputSchemaError(f"output_schema is not JSON-serializable: {exc}") from exc
    if len(encoded.encode("utf-8")) > MAX_SCHEMA_BYTES:
        raise OutputSchemaError(
            f"output_schema exceeds max size of {MAX_SCHEMA_BYTES} bytes"
        )
    nodes = _count_nodes(schema)
    if nodes > MAX_SCHEMA_NODES:
        raise OutputSchemaError(
            f"output_schema exceeds max node count of {MAX_SCHEMA_NODES}"
        )
    _check_schema_node(schema, path="$", depth=1)
    return dict(schema)


def _count_nodes(value: Any) -> int:
    if isinstance(value, dict):
        return 1 + sum(_count_nodes(v) for v in value.values())
    if isinstance(value, list):
        return 1 + sum(_count_nodes(v) for v in value)
    return 1


def _check_schema_node(schema: Any, *, path: str, depth: int) -> None:
    if depth > MAX_SCHEMA_DEPTH:
        raise OutputSchemaError(
            f"output_schema exceeds max depth of {MAX_SCHEMA_DEPTH} at {path}"
        )
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        raise OutputSchemaError(f"{path}: JSON Schema nodes must be objects")
    for key in schema:
        if key in _UNSUPPORTED_INGRESS:
            raise OutputSchemaError(f"{path}: {key} is not supported in output_schema")
    raw_type = schema.get("type")
    if raw_type is not None:
        names = raw_type if isinstance(raw_type, list) else [raw_type]
        if not names:
            raise OutputSchemaError(f"{path}: type list must not be empty")
        for item in names:
            if not isinstance(item, str) or item not in _JSON_TYPES:
                raise OutputSchemaError(
                    f"{path}: type must be one of {sorted(_JSON_TYPES)} or a list of those"
                )
    props = schema.get("properties")
    if props is not None:
        if not isinstance(props, dict):
            raise OutputSchemaError(f"{path}: properties must be an object")
        for key, child in props.items():
            if not isinstance(key, str):
                raise OutputSchemaError(f"{path}: property names must be strings")
            _check_schema_node(child, path=f"{path}.{key}", depth=depth + 1)
    required = schema.get("required")
    if required is not None:
        if not isinstance(required, list) or not all(isinstance(k, str) for k in required):
            raise OutputSchemaError(f"{path}: required must be an array of strings")
    additional = schema.get("additionalProperties")
    if additional is not None and not isinstance(additional, (bool, dict)):
        raise OutputSchemaError(f"{path}: additionalProperties must be a boolean or schema")
    if isinstance(additional, dict):
        _check_schema_node(additional, path=f"{path}.additionalProperties", depth=depth + 1)
    items = schema.get("items")
    if items is not None:
        if isinstance(items, list):
            raise OutputSchemaError(f"{path}: tuple-form items arrays are not supported")
        _check_schema_node(items, path=f"{path}.items", depth=depth + 1)
    for combinator in ("anyOf", "oneOf"):
        options = schema.get(combinator)
        if options is None:
            continue
        if not isinstance(options, list) or not options:
            raise OutputSchemaError(f"{path}: {combinator} must be a non-empty array")
        for index, option in enumerate(options):
            _check_schema_node(
                option, path=f"{path}.{combinator}[{index}]", depth=depth + 1
            )
    enum = schema.get("enum")
    if enum is not None and not isinstance(enum, list):
        raise OutputSchemaError(f"{path}: enum must be an array")
    for bound in ("minLength", "maxLength", "minItems", "maxItems"):
        raw = schema.get(bound)
        if raw is None:
            continue
        if not isinstance(raw, int) or isinstance(raw, bool) or raw < 0:
            raise OutputSchemaError(f"{path}: {bound} must be a non-negative integer")
    for bound in ("minimum", "maximum"):
        raw = schema.get(bound)
        if raw is None:
            continue
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise OutputSchemaError(f"{path}: {bound} must be a number")
    for key, raw in schema.items():
        if isinstance(raw, str) and len(raw) > MAX_SCHEMA_STRING:
            raise OutputSchemaError(f"{path}.{key}: string exceeds max length")


def extract_json_value(text: Optional[str]) -> Tuple[Any, Optional[str]]:
    """Parse JSON from raw text or a fenced markdown block.

    Returns ``(value, None)`` on success or ``(None, error)`` on failure.
    """
    if text is None:
        return None, "structured output is empty"
    raw = str(text)
    if len(raw) > MAX_OUTPUT_CHARS:
        raw = raw[:MAX_OUTPUT_CHARS]
    stripped = raw.strip()
    if not stripped:
        return None, "structured output is empty"

    parsed, err = _try_load(stripped)
    if err is None:
        return parsed, None

    for match in _FENCE_RE.finditer(stripped):
        inner = (match.group(1) or "").strip()
        if not inner:
            continue
        parsed, fence_err = _try_load(inner)
        if fence_err is None:
            return parsed, None

    extracted = _first_json_value(stripped)
    if extracted is not None:
        return extracted, None
    return None, "structured output is not valid JSON"


def _try_load(text: str) -> Tuple[Any, Optional[str]]:
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, f"JSON parse error: {exc.msg}"


def _first_json_value(text: str) -> Any:
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            value, _end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        return value
    return None


def parse_and_validate(text: Optional[str], schema: Dict[str, Any]) -> StructuredParseResult:
    """Extract JSON from model text and validate it against ``schema``."""
    value, extract_error = extract_json_value(text)
    if extract_error:
        return StructuredParseResult(ok=False, error=extract_error, extracted=False)
    result = validate_json_value(value, schema)
    if result.ok:
        return StructuredParseResult(ok=True, value=value, extracted=True)
    parts = [f"{i.path or '$'}: {i.message}" for i in result.issues]
    error = (
        "structured output validation failed: " + "; ".join(parts)
        if parts
        else "structured output validation failed"
    )
    return StructuredParseResult(
        ok=False,
        value=value,
        error=error,
        issues=list(result.issues),
        extracted=True,
    )


def structured_instruction(schema: Dict[str, Any], *, name: str) -> str:
    """Prompt block appended to the aggregator / repair user message."""
    encoded = json.dumps(schema, ensure_ascii=False, indent=2)
    return (
        f"{STRUCTURED_OUTPUT_MARKER}\n"
        "Return ONLY a JSON value that validates against this JSON Schema. "
        "Do not wrap the JSON in markdown unless you use a single ```json fence. "
        "Do not add commentary before or after the JSON.\n"
        f"Schema name: {name}\n"
        f"Schema:\n{encoded}"
    )


def repair_instruction(
    schema: Dict[str, Any],
    *,
    name: str,
    previous: str,
    error: str,
) -> str:
    """Repair prompt: prior output plus exact validation errors."""
    preview = previous if len(previous) <= 4000 else previous[:3997] + "..."
    return (
        f"{STRUCTURED_OUTPUT_REPAIR_MARKER}\n"
        "The previous final answer failed JSON Schema validation. "
        "Return ONLY a corrected JSON value. No commentary.\n"
        f"Schema name: {name}\n"
        f"Validation errors:\n{error}\n"
        f"Previous output:\n{preview}\n"
        f"Schema:\n{json.dumps(schema, ensure_ascii=False, indent=2)}"
    )


def openai_response_format(schema: Dict[str, Any], *, name: str) -> Dict[str, Any]:
    """OpenAI Chat Completions ``response_format`` for json_schema mode."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": False,
            "schema": schema,
        },
    }


def sanitize_structured_error(message: str) -> str:
    """Redact secrets and cap the stored / returned validation error."""
    text = " ".join(str(message or "").split())
    redacted = redact_secrets(text)
    cleaned = redacted if isinstance(redacted, str) else "structured output validation failed"
    if len(cleaned) > 800:
        cleaned = cleaned[:797] + "..."
    return cleaned


def public_structured_output(value: Any) -> Any:
    """Secret-redacted structured output for API / SSE payloads."""
    if value is None:
        return None
    return redact_secrets(value)


def clamp_repair_retries(value: Any, *, default: int = 2) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else 0


def synthesize_schema_instance(schema: Any) -> Any:
    """Build a deterministic JSON value that should satisfy ``schema``.

    Used by the mock LLM so offline structured-output runs stay green.
    """
    if not isinstance(schema, dict):
        return None
    if "const" in schema:
        return schema.get("const")
    enum = schema.get("enum")
    if isinstance(enum, list) and enum:
        return enum[0]
    for combinator in ("anyOf", "oneOf"):
        options = schema.get(combinator)
        if isinstance(options, list) and options:
            return synthesize_schema_instance(options[0])
    type_names = schema.get("type")
    if isinstance(type_names, list):
        preferred = [t for t in type_names if t != "null"]
        type_name = preferred[0] if preferred else (type_names[0] if type_names else "")
    else:
        type_name = type_names or ""
    if not type_name:
        if isinstance(schema.get("properties"), dict):
            type_name = "object"
        elif "items" in schema:
            type_name = "array"
        else:
            return {"ok": True}
    if type_name == "null":
        return None
    if type_name == "boolean":
        return True
    if type_name == "integer":
        minimum = schema.get("minimum")
        if isinstance(minimum, (int, float)) and not isinstance(minimum, bool):
            return int(minimum) if minimum == int(minimum) else int(minimum) + 1
        return 1
    if type_name == "number":
        minimum = schema.get("minimum")
        if isinstance(minimum, (int, float)) and not isinstance(minimum, bool):
            return minimum
        return 1.0
    if type_name == "string":
        min_length = schema.get("minLength")
        text = "mock"
        if isinstance(min_length, int) and min_length > len(text):
            text = text + ("x" * (min_length - len(text)))
        max_length = schema.get("maxLength")
        if isinstance(max_length, int) and max_length >= 0:
            text = text[:max_length]
        return text
    if type_name == "array":
        items = schema.get("items") if isinstance(schema.get("items"), dict) else {}
        min_items = schema.get("minItems")
        count = min_items if isinstance(min_items, int) and min_items > 0 else 1
        max_items = schema.get("maxItems")
        if isinstance(max_items, int) and max_items >= 0:
            count = min(count, max_items)
        return [synthesize_schema_instance(items) for _ in range(count)]
    # object (default)
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = schema.get("required") if isinstance(schema.get("required"), list) else list(props)
    out: Dict[str, Any] = {}
    for key in required:
        if not isinstance(key, str):
            continue
        child = props.get(key) if isinstance(props.get(key), dict) else {}
        out[key] = synthesize_schema_instance(child)
    if schema.get("additionalProperties") is not False:
        for key, child in props.items():
            if key not in out:
                out[str(key)] = synthesize_schema_instance(child if isinstance(child, dict) else {})
    return out


def extract_schema_from_prompt(text: str) -> Optional[Dict[str, Any]]:
    """Best-effort schema object from a structured-output prompt."""
    marker = "Schema:\n"
    idx = text.find(marker)
    blob = text[idx + len(marker) :] if idx >= 0 else text
    value, err = extract_json_value(blob)
    if err is None and isinstance(value, dict):
        return value
    return None
