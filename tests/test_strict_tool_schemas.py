from __future__ import annotations

import copy

import pytest

from proagent_os.professional.tools.base import Tool, ToolContext, ToolRegistry, ToolResult
from proagent_os.professional.tools.builtins import (
    ClockTool,
    EmitRecommendationTool,
    FileReadTool,
    HttpFetchTool,
    KbSearchTool,
    RequestRunApprovalTool,
    build_builtin_registry,
)
from proagent_os.professional.tools.strict_schema import (
    prepare_tool_arguments,
    to_strict_openai_tool,
    to_strict_parameters_schema,
)


def _fn_tool(name: str, parameters: dict, description: str = "d") -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def test_optional_fields_become_required_and_nullable():
    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "search text"},
            "top_k": {"type": "integer", "description": "hit count"},
        },
        "required": ["query"],
    }
    original = copy.deepcopy(schema)
    normalized, compatible, optional = to_strict_parameters_schema(schema)
    assert schema == original
    assert compatible is True
    assert optional == {"top_k"}
    assert normalized["additionalProperties"] is False
    assert set(normalized["required"]) == {"query", "top_k"}
    assert normalized["properties"]["query"]["type"] == "string"
    assert normalized["properties"]["query"]["description"] == "search text"
    top_k = normalized["properties"]["top_k"]
    assert top_k["description"] == "hit count"
    assert top_k["type"] == ["integer", "null"]


def test_nested_objects_and_array_items_are_closed_recursively():
    schema = {
        "type": "object",
        "properties": {
            "filter": {
                "type": "object",
                "properties": {
                    "tag": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["tag"],
            },
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "note": {"type": "string"},
                    },
                    "required": ["id"],
                },
            },
        },
        "required": ["filter"],
    }
    normalized, compatible, optional = to_strict_parameters_schema(schema)
    assert compatible is True
    assert optional == {"rows"}
    nested = normalized["properties"]["filter"]
    # filter is required, so the object itself is not widened to null.
    assert nested["type"] == "object"
    assert nested["additionalProperties"] is False
    assert set(nested["required"]) == {"tag", "limit"}
    assert nested["properties"]["limit"]["type"] == ["integer", "null"]
    rows = normalized["properties"]["rows"]
    assert rows["type"] == ["array", "null"]
    item = rows["items"]
    assert item["additionalProperties"] is False
    assert set(item["required"]) == {"id", "note"}
    assert item["properties"]["note"]["type"] == ["string", "null"]


def test_already_nullable_optional_does_not_duplicate_null():
    schema = {
        "type": "object",
        "properties": {
            "label": {"type": ["string", "null"]},
        },
        "required": [],
    }
    normalized, compatible, optional = to_strict_parameters_schema(schema)
    assert compatible is True
    assert optional == {"label"}
    assert normalized["properties"]["label"]["type"] == ["string", "null"]
    assert normalized["required"] == ["label"]


def test_enum_and_description_are_preserved_and_null_added():
    schema = {
        "type": "object",
        "properties": {
            "mode": {
                "type": "string",
                "description": "retrieval mode",
                "enum": ["bm25", "hybrid"],
            },
        },
        "required": [],
    }
    normalized, compatible, _optional = to_strict_parameters_schema(schema)
    assert compatible is True
    mode = normalized["properties"]["mode"]
    assert mode["description"] == "retrieval mode"
    assert mode["type"] == ["string", "null"]
    assert mode["enum"] == ["bm25", "hybrid", None]


def test_free_form_object_and_additional_properties_true_are_incompatible():
    free_form = {"type": "object"}
    copied, compatible, optional = to_strict_parameters_schema(free_form)
    assert compatible is False
    assert optional == set()
    assert copied == free_form
    assert copied is not free_form

    open_map = {
        "type": "object",
        "properties": {"q": {"type": "string"}},
        "required": ["q"],
        "additionalProperties": True,
    }
    copied, compatible, optional = to_strict_parameters_schema(open_map)
    assert compatible is False
    assert optional == set()
    assert copied["additionalProperties"] is True

    pattern = {
        "type": "object",
        "properties": {"q": {"type": "string"}},
        "patternProperties": {"^x-": {"type": "string"}},
    }
    _copied, compatible, _optional = to_strict_parameters_schema(pattern)
    assert compatible is False


def test_to_strict_openai_tool_sets_strict_or_falls_back():
    compatible = _fn_tool(
        "kb_search",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer"},
            },
            "required": ["query"],
        },
    )
    strict = to_strict_openai_tool(compatible)
    assert compatible["function"].get("strict") is None
    assert strict["function"]["strict"] is True
    assert strict["function"]["parameters"]["additionalProperties"] is False
    assert "top_k" in strict["function"]["parameters"]["required"]

    incompatible = _fn_tool(
        "mcp_map",
        {"type": "object", "additionalProperties": True},
    )
    fallback = to_strict_openai_tool(incompatible)
    assert fallback["function"].get("strict") is not True
    assert fallback["function"]["parameters"]["additionalProperties"] is True


@pytest.mark.parametrize(
    "tool_cls",
    [KbSearchTool, FileReadTool, HttpFetchTool, ClockTool],
)
def test_builtin_closed_tools_normalize_cleanly(tool_cls):
    normalized, compatible, _optional = to_strict_parameters_schema(tool_cls.parameters)
    assert compatible is True
    assert normalized["additionalProperties"] is False
    props = tool_cls.parameters.get("properties") or {}
    assert set(normalized.get("required") or []) == set(props)


def test_builtin_free_form_action_tools_fall_back_without_error():
    for tool_cls in (EmitRecommendationTool, RequestRunApprovalTool):
        copied, compatible, optional = to_strict_parameters_schema(tool_cls.parameters)
        assert compatible is False
        assert optional == set()
        assert copied == tool_cls.parameters
        exported = to_strict_openai_tool(tool_cls().openai_tool())
        assert exported["function"].get("strict") is not True


def test_all_builtin_registry_tools_normalize_without_raising():
    registry = build_builtin_registry(strict_schema=True)
    for item in registry.openai_tools():
        converted = to_strict_openai_tool(item)
        assert converted["type"] == "function"
        assert "name" in converted["function"]


def test_prepare_strips_optional_null_for_handler_defaults():
    schema = KbSearchTool.parameters
    cleaned, err = prepare_tool_arguments(
        schema, {"query": "conversion", "top_k": None}, strict_mode=True
    )
    assert err is None
    assert cleaned == {"query": "conversion"}
    assert "top_k" not in cleaned


def test_prepare_rejects_missing_required_wrong_type_bool_enum_and_extras():
    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "top_k": {"type": "integer"},
            "mode": {"type": "string", "enum": ["bm25", "hybrid"]},
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    _cleaned, err = prepare_tool_arguments(schema, {}, strict_mode=True)
    assert err is not None and "query" in err

    _cleaned, err = prepare_tool_arguments(
        schema, {"query": "q", "top_k": True}, strict_mode=True
    )
    assert err is not None
    assert "integer" in err or "bool" in err.lower() or "boolean" in err

    _cleaned, err = prepare_tool_arguments(
        schema, {"query": "q", "mode": "vector"}, strict_mode=True
    )
    assert err is not None and "enum" in err

    _cleaned, err = prepare_tool_arguments(
        schema, {"query": "q", "surprise": 1}, strict_mode=True
    )
    assert err is not None and "additional" in err

    _cleaned, err = prepare_tool_arguments(schema, ["not", "an", "object"])  # type: ignore[arg-type]
    assert err is not None


class _KbLikeTool(Tool):
    name = "kb_like"
    description = "search"
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "top_k": {"type": "integer"},
            "mode": {"type": "string", "enum": ["bm25", "hybrid"]},
        },
        "required": ["query"],
    }

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def run(self, arguments, ctx):  # noqa: ANN001
        self.calls.append(dict(arguments))
        top_k = arguments.get("top_k", 5)
        return ToolResult(
            ok=True,
            output={"query": arguments.get("query"), "top_k": top_k, "mode": arguments.get("mode")},
            error=None,
        )


@pytest.mark.asyncio
async def test_invoke_strips_optional_null_and_uses_handler_default():
    tool = _KbLikeTool()
    registry = ToolRegistry(
        strict_schema=True,
        llm_strict_tools=True,
        tool_validate_args=True,
    )
    registry.register(tool)
    result = await registry.invoke(
        "kb_like",
        {"query": "conversion", "top_k": None, "mode": None},
        ToolContext(tenant_id="t1"),
    )
    assert result.ok is True
    assert tool.calls == [{"query": "conversion"}]
    assert result.output["top_k"] == 5


@pytest.mark.asyncio
async def test_invoke_invalid_arguments_do_not_run_handler():
    tool = _KbLikeTool()
    registry = ToolRegistry(
        strict_schema=True,
        llm_strict_tools=True,
        tool_validate_args=False,
    )
    registry.register(tool)
    ctx = ToolContext(tenant_id="t1")

    missing = await registry.invoke("kb_like", {}, ctx)
    assert missing.ok is False
    assert (missing.error or "").startswith("invalid_arguments:")
    assert missing.output["error"] == "invalid_arguments"
    assert missing.output["executed"] is False

    wrong = await registry.invoke("kb_like", {"query": "q", "top_k": True}, ctx)
    assert wrong.ok is False
    assert (wrong.error or "").startswith("invalid_arguments:")

    extra = await registry.invoke("kb_like", {"query": "q", "surprise": 1}, ctx)
    assert extra.ok is False
    assert (extra.error or "").startswith("invalid_arguments:")

    bad_enum = await registry.invoke("kb_like", {"query": "q", "mode": "vector"}, ctx)
    assert bad_enum.ok is False
    assert (bad_enum.error or "").startswith("invalid_arguments:")

    assert tool.calls == []


@pytest.mark.asyncio
async def test_default_flags_leave_export_and_invoke_unchanged():
    tool = _KbLikeTool()
    registry = ToolRegistry(strict_schema=True, llm_strict_tools=False, tool_validate_args=False)
    registry.register(tool)
    registry.register(KbSearchTool())
    exported = registry.openai_tools(["kb_search"])
    assert exported[0]["function"].get("strict") is None
    assert exported[0]["function"]["parameters"] == KbSearchTool.parameters
    # Optional omitted / extra keys stay on the historical path: existing
    # schema validation still allows omitted optional fields, and a null
    # optional is not rewritten unless the new flags are on.
    result = await registry.invoke(
        "kb_like", {"query": "x"}, ToolContext(tenant_id="t1")
    )
    assert result.ok is True
    assert tool.calls == [{"query": "x"}]
    assert result.output["top_k"] == 5


def test_openai_tools_strict_kwarg_and_settings_default(monkeypatch):
    registry = build_builtin_registry(strict_schema=True)
    default_export = registry.openai_tools(["kb_search", "emit_recommendation"])
    assert all(item["function"].get("strict") is None for item in default_export)
    assert default_export[0]["function"]["parameters"] == KbSearchTool.parameters

    forced = registry.openai_tools(["kb_search", "emit_recommendation"], strict=True)
    by_name = {item["function"]["name"]: item["function"] for item in forced}
    assert by_name["kb_search"]["strict"] is True
    assert by_name["kb_search"]["parameters"]["additionalProperties"] is False
    assert "top_k" in by_name["kb_search"]["parameters"]["required"]
    # Free-form action object cannot enter strict mode.
    assert by_name["emit_recommendation"].get("strict") is not True

    monkeypatch.setenv("PROAGENT_LLM_STRICT_TOOLS", "true")
    from proagent_os.config import get_settings

    get_settings.cache_clear()
    live = build_builtin_registry(strict_schema=True)
    enabled = live.to_openai_tools(["file_read"])
    assert enabled[0]["function"]["strict"] is True
    get_settings.cache_clear()


def test_prepare_does_not_mutate_input_arguments():
    args = {"query": "q", "top_k": None}
    snapshot = copy.deepcopy(args)
    cleaned, err = prepare_tool_arguments(KbSearchTool.parameters, args, strict_mode=True)
    assert err is None
    assert args == snapshot
    assert cleaned == {"query": "q"}
