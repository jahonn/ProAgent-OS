"""OpenAI ``strict: true`` tool schemas and pre-invocation argument checks.

Production OpenAI-compatible harnesses send function tools with ``strict: true``
so the constrained decoder emits JSON that matches the schema. OpenAI requires:

* every object with ``properties`` sets ``additionalProperties: false``
* every property is listed in ``required``
* originally optional properties accept ``null`` so the model can omit them

This module is a pure, stdlib-only normalizer plus a lightweight argument
check. Dynamic / free-form schemas that cannot be represented in strict mode
are left unchanged so a single incompatible tool does not fail the whole LLM
request. Existing Python handlers keep their default arguments because
``prepare_tool_arguments`` strips ``null`` for originally optional keys whose
original schema did not allow null.

See docs/TOOLS.md. Opt-in via ``PROAGENT_LLM_STRICT_TOOLS`` (default false).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Keywords OpenAI strict structured outputs cannot represent. Presence of any
# of these anywhere in the schema makes the tool fall back to non-strict.
_UNSUPPORTED_KEYWORDS = frozenset(
    {
        "patternProperties",
        "unevaluatedProperties",
        "dependentSchemas",
        "dependentRequired",
        "propertyNames",
        "prefixItems",
        "$ref",
        "$dynamicRef",
        "$recursiveRef",
        "if",
        "then",
        "else",
        "not",
        "contains",
        "unevaluatedItems",
    }
)


def _deepcopy_schema(schema: Any) -> Any:
    return copy.deepcopy(schema)


def _as_dict(schema: Any) -> Optional[Dict[str, Any]]:
    return schema if isinstance(schema, dict) else None


def _type_names(schema: Dict[str, Any]) -> List[str]:
    raw = schema.get("type")
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(t) for t in raw]
    return [str(raw)]


def _allows_null(schema: Any) -> bool:
    node = _as_dict(schema)
    if node is None:
        return False
    if "null" in _type_names(node):
        return True
    enum = node.get("enum")
    if isinstance(enum, list) and None in enum:
        return True
    for key in ("anyOf", "oneOf"):
        options = node.get(key)
        if isinstance(options, list) and any(_allows_null(opt) for opt in options):
            return True
    return False


def _is_object_schema(schema: Dict[str, Any]) -> bool:
    types = _type_names(schema)
    if "object" in types:
        return True
    if not types and isinstance(schema.get("properties"), dict):
        return True
    return False


def _has_unsupported_keyword(schema: Any) -> bool:
    if isinstance(schema, dict):
        if any(key in schema for key in _UNSUPPORTED_KEYWORDS):
            return True
        return any(_has_unsupported_keyword(value) for value in schema.values())
    if isinstance(schema, list):
        return any(_has_unsupported_keyword(item) for item in schema)
    return False


def _additional_properties_incompatible(schema: Dict[str, Any]) -> bool:
    if "additionalProperties" not in schema:
        return False
    extra = schema.get("additionalProperties")
    if extra is True:
        return True
    if isinstance(extra, dict):
        return True
    return False


def _object_is_free_form(schema: Dict[str, Any]) -> bool:
    """True when an object cannot be closed for OpenAI strict mode."""
    if not _is_object_schema(schema):
        return False
    props = schema.get("properties")
    has_props = isinstance(props, dict)
    extra = schema.get("additionalProperties", None)
    if extra is True or isinstance(extra, dict):
        return True
    if not has_props:
        # type: object with no properties is a free-form map unless the
        # schema already closed it with additionalProperties: false.
        return extra is not False
    return False


def _schema_is_strict_compatible(schema: Any) -> bool:
    if not isinstance(schema, dict):
        return False
    if _has_unsupported_keyword(schema):
        return False
    return _node_is_strict_compatible(schema)


def _node_is_strict_compatible(schema: Any) -> bool:
    node = _as_dict(schema)
    if node is None:
        # Boolean schemas / non-objects are not valid OpenAI parameter nodes.
        return False
    if _additional_properties_incompatible(node) or _object_is_free_form(node):
        return False
    props = node.get("properties")
    if isinstance(props, dict):
        for child in props.values():
            if not _node_is_strict_compatible(child):
                return False
    items = node.get("items")
    if items is not None:
        if isinstance(items, list):
            return False
        if not _node_is_strict_compatible(items):
            return False
    for key in ("anyOf", "oneOf", "allOf"):
        options = node.get(key)
        if options is None:
            continue
        if not isinstance(options, list) or not options:
            return False
        if not all(_node_is_strict_compatible(opt) for opt in options):
            return False
    extra = node.get("additionalProperties")
    if extra is False:
        pass
    return True


def _make_nullable(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Widen ``schema`` so JSON ``null`` is accepted. Does not duplicate null."""
    if _allows_null(schema):
        return schema
    out = dict(schema)
    type_raw = out.get("type")
    if isinstance(type_raw, str):
        out["type"] = [type_raw, "null"]
    elif isinstance(type_raw, list):
        names = [str(t) for t in type_raw]
        if "null" not in names:
            names.append("null")
        out["type"] = names
    elif isinstance(out.get("anyOf"), list):
        options = list(out["anyOf"])
        options.append({"type": "null"})
        out["anyOf"] = options
    elif isinstance(out.get("oneOf"), list):
        options = list(out["oneOf"])
        options.append({"type": "null"})
        out["oneOf"] = options
    else:
        # No type / combinator: wrap so description and other keywords stay.
        description = out.pop("description", None)
        wrapped: Dict[str, Any] = {"anyOf": [out, {"type": "null"}]}
        if description is not None:
            wrapped["description"] = description
        out = wrapped
    enum = out.get("enum")
    if isinstance(enum, list) and None not in enum:
        out["enum"] = list(enum) + [None]
    return out


def _normalize_node(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Return a strict-mode copy of one schema node. Caller already checked compatibility."""
    out = _deepcopy_schema(schema)
    if not isinstance(out, dict):
        return schema

    for key in ("anyOf", "oneOf", "allOf"):
        options = out.get(key)
        if isinstance(options, list):
            out[key] = [
                _normalize_node(opt) if isinstance(opt, dict) else opt for opt in options
            ]

    items = out.get("items")
    if isinstance(items, dict):
        out["items"] = _normalize_node(items)

    props = out.get("properties")
    if isinstance(props, dict) or _is_object_schema(out):
        properties: Dict[str, Any] = dict(props) if isinstance(props, dict) else {}
        original_required = out.get("required") or []
        required_set: Set[str] = set()
        if isinstance(original_required, Sequence) and not isinstance(
            original_required, (str, bytes)
        ):
            required_set = {str(k) for k in original_required}

        normalized_props: Dict[str, Any] = {}
        for name, child in properties.items():
            child_schema = child if isinstance(child, dict) else {}
            nested = _normalize_node(child_schema) if child_schema else {"type": "null"}
            if name not in required_set:
                nested = _make_nullable(nested)
            normalized_props[str(name)] = nested

        out["properties"] = normalized_props
        # OpenAI strict mode: every property is required.
        required_ordered: List[str] = []
        seen: Set[str] = set()
        if isinstance(original_required, Sequence) and not isinstance(
            original_required, (str, bytes)
        ):
            for key in original_required:
                name = str(key)
                if name in normalized_props and name not in seen:
                    required_ordered.append(name)
                    seen.add(name)
        for name in normalized_props:
            if name not in seen:
                required_ordered.append(name)
                seen.add(name)
        out["required"] = required_ordered
        out["additionalProperties"] = False
        if "type" not in out:
            out["type"] = "object"
    return out


def to_strict_parameters_schema(
    schema: dict,
) -> Tuple[dict, bool, Set[str]]:
    """Normalize a tool ``parameters`` object for OpenAI ``strict: true``.

    Returns ``(normalized_schema, is_strict_compatible, optional_nullable_top_level_keys)``.
    The input is never mutated. Incompatible schemas return
    ``(original_copy, False, set())``.
    """
    if not isinstance(schema, dict):
        return {}, False, set()

    original = _deepcopy_schema(schema)
    if not _is_object_schema(original) and "properties" not in original:
        return original, False, set()
    if not _schema_is_strict_compatible(original):
        return original, False, set()

    normalized = _normalize_node(original)
    optional_keys: Set[str] = set()
    props = original.get("properties")
    required_set = _originally_required(original)
    if isinstance(props, dict):
        for name in props:
            if str(name) in required_set:
                continue
            # Originally optional. After normalize the exported schema accepts
            # null even when the original schema did not.
            optional_keys.add(str(name))
    return normalized, True, optional_keys


def to_strict_openai_tool(tool_def: dict) -> dict:
    """Return an OpenAI function-tool dict, strict when the schema allows it.

    Compatible tools get ``function.strict = True`` and a normalized
    ``parameters`` object. Incompatible tools are returned as a copy without
    enabling strict mode, so one free-form MCP schema cannot break the request.
    """
    if not isinstance(tool_def, dict):
        return {}
    out = _deepcopy_schema(tool_def)
    function = out.get("function")
    if not isinstance(function, dict):
        # Also accept a bare function object {name, parameters, ...}.
        if "parameters" in out or "name" in out:
            function = out
        else:
            return out

    parameters = function.get("parameters")
    if not isinstance(parameters, dict):
        parameters = {"type": "object", "properties": {}}
    normalized, compatible, _optional = to_strict_parameters_schema(parameters)
    if compatible:
        function["parameters"] = normalized
        function["strict"] = True
    else:
        function["parameters"] = parameters if isinstance(function.get("parameters"), dict) else parameters
        # Leave strict unset / unchanged-false so the provider does not reject
        # the tool. Drop an explicit True that we cannot honor.
        if function.get("strict") is True:
            function.pop("strict", None)
    if function is not out and "function" in out:
        out["function"] = function
        if "type" not in out:
            out["type"] = "function"
    return out


def _originally_required(schema: Dict[str, Any]) -> Set[str]:
    required = schema.get("required") or []
    if isinstance(required, Sequence) and not isinstance(required, (str, bytes)):
        return {str(k) for k in required}
    return set()


def _property_map(schema: Dict[str, Any]) -> Dict[str, Any]:
    props = schema.get("properties")
    return props if isinstance(props, dict) else {}


def _strip_optional_nulls(arguments: Any, schema: Any) -> Any:
    """Drop ``None`` for originally optional keys whose schema did not allow null."""
    node = _as_dict(schema)
    if node is None:
        return arguments
    if isinstance(arguments, dict) and (_is_object_schema(node) or _property_map(node)):
        props = _property_map(node)
        required = _originally_required(node)
        cleaned: Dict[str, Any] = {}
        for key, value in arguments.items():
            child_schema = props.get(key)
            if (
                value is None
                and key in props
                and key not in required
                and not _allows_null(child_schema)
            ):
                continue
            if isinstance(child_schema, dict):
                cleaned[key] = _strip_optional_nulls(value, child_schema)
            else:
                cleaned[key] = value
        return cleaned
    if isinstance(arguments, list):
        items = node.get("items")
        if isinstance(items, dict):
            return [_strip_optional_nulls(item, items) for item in arguments]
    return arguments


def _matches_type(value: Any, type_name: str) -> bool:
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "integer":
        # bool is a subclass of int in Python — reject it here.
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "number":
        if isinstance(value, bool):
            return False
        return isinstance(value, (int, float))
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "null":
        return value is None
    return True


def _enum_ok(value: Any, schema: Dict[str, Any]) -> bool:
    enum = schema.get("enum")
    if not isinstance(enum, list):
        return True
    return value in enum


def _validate_value(
    value: Any,
    schema: Any,
    path: str,
    *,
    strict_mode: bool,
) -> Optional[str]:
    node = _as_dict(schema)
    if node is None:
        return None

    type_names = _type_names(node)
    if type_names and not any(_matches_type(value, t) for t in type_names):
        expected = "|".join(type_names)
        return f"{path or '$'}: expected {expected}, got {type(value).__name__}"

    if value is None:
        if type_names and "null" not in type_names and not _allows_null(node):
            return f"{path or '$'}: null is not allowed"
        return None

    if not _enum_ok(value, node):
        return f"{path or '$'}: value not in enum"

    for key in ("anyOf", "oneOf"):
        options = node.get(key)
        if isinstance(options, list) and options:
            errors = []
            matched = False
            for opt in options:
                err = _validate_value(value, opt, path, strict_mode=strict_mode)
                if err is None:
                    matched = True
                    break
                errors.append(err)
            if not matched:
                return errors[0] if errors else f"{path or '$'}: value did not match {key}"

    if isinstance(value, dict) and (not type_names or "object" in type_names or _property_map(node)):
        props = _property_map(node)
        required = _originally_required(node)
        for key in required:
            if key not in value:
                child_path = f"{path}.{key}" if path else key
                return f"{child_path}: required property missing"
            child_schema = props.get(key)
            if value[key] is None and not _allows_null(child_schema):
                child_path = f"{path}.{key}" if path else key
                return f"{child_path}: required property is null"
        additional = node.get("additionalProperties", True)
        closed = additional is False or (strict_mode and isinstance(node.get("properties"), dict))
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            if key in props:
                err = _validate_value(
                    child, props[key], child_path, strict_mode=strict_mode
                )
                if err:
                    return err
            elif closed:
                return f"{child_path}: additional property not allowed"
            elif isinstance(additional, dict):
                err = _validate_value(
                    child, additional, child_path, strict_mode=strict_mode
                )
                if err:
                    return err

    if isinstance(value, list) and (not type_names or "array" in type_names):
        items = node.get("items")
        if isinstance(items, dict):
            for idx, child in enumerate(value):
                child_path = f"{path}[{idx}]" if path else f"[{idx}]"
                err = _validate_value(child, items, child_path, strict_mode=strict_mode)
                if err:
                    return err
    return None


def prepare_tool_arguments(
    tool_schema: dict,
    arguments: dict,
    *,
    strict_mode: bool = False,
) -> Tuple[dict, Optional[str]]:
    """Strip optional nulls and run a lightweight deterministic argument check.

    Returns ``(cleaned_args, None)`` on success or ``(arguments, error_message)``
    on failure. ``arguments`` is returned unchanged on failure so callers can
    still log the original payload.

    Optional ``null`` values are stripped when the original property schema did
    not allow null, so Python handlers with default arguments do not receive
    ``None``. That strip is safe even when ``strict_mode`` is false.
    """
    if not isinstance(arguments, dict):
        return arguments, f"arguments must be an object, got {type(arguments).__name__}"

    schema: Dict[str, Any]
    if not isinstance(tool_schema, dict) or not tool_schema:
        schema = {"type": "object", "properties": {}, "additionalProperties": True}
    else:
        schema = tool_schema

    cleaned = _strip_optional_nulls(arguments, schema)
    if not isinstance(cleaned, dict):
        return arguments, "arguments must be an object"

    check_schema = schema
    if strict_mode:
        normalized, compatible, _optional = to_strict_parameters_schema(schema)
        if compatible:
            # Validate against the closed strict schema (all keys required,
            # additionalProperties false) AFTER stripping optional nulls, then
            # re-check required originally-required keys on the cleaned dict.
            # Optional keys that were stripped are absent; the original schema
            # is the right check for "required" after the strip.
            check_schema = schema
            extra_err = _validate_closed_extras(cleaned, normalized, "")
            if extra_err:
                return arguments, extra_err

    err = _validate_value(cleaned, check_schema, "", strict_mode=strict_mode)
    if err:
        return arguments, err
    return cleaned, None


def _validate_closed_extras(arguments: Any, strict_schema: Any, path: str) -> Optional[str]:
    """Reject unknown keys using the normalized strict schema."""
    node = _as_dict(strict_schema)
    if node is None or not isinstance(arguments, dict):
        return None
    props = _property_map(node)
    if node.get("additionalProperties") is False or props:
        for key, child in arguments.items():
            child_path = f"{path}.{key}" if path else str(key)
            if props and key not in props:
                return f"{child_path}: additional property not allowed"
            if key in props:
                child_schema = props[key]
                if isinstance(child, dict):
                    err = _validate_closed_extras(child, child_schema, child_path)
                    if err:
                        return err
                elif isinstance(child, list) and isinstance(child_schema, dict):
                    items = child_schema.get("items")
                    if isinstance(items, dict):
                        for idx, item in enumerate(child):
                            if isinstance(item, dict):
                                err = _validate_closed_extras(
                                    item, items, f"{child_path}[{idx}]"
                                )
                                if err:
                                    return err
    return None


def originally_optional_keys(schema: dict) -> Set[str]:
    """Top-level property names that were not in the original ``required`` list."""
    if not isinstance(schema, dict):
        return set()
    props = _property_map(schema)
    required = _originally_required(schema)
    return {str(name) for name in props if str(name) not in required}


def invalid_arguments_result_payload(tool_name: str, message: str) -> Dict[str, Any]:
    """Structured observation for a pre-invocation argument failure."""
    return {
        "error": "invalid_arguments",
        "tool": tool_name,
        "message": message,
        "executed": False,
    }


def invalid_arguments_error(message: str) -> str:
    text = (message or "invalid arguments").strip()
    if text.startswith("invalid_arguments:"):
        return text
    return f"invalid_arguments: {text}"
