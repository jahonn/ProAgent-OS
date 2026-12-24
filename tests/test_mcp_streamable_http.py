"""Opt-in MCP Streamable HTTP adapter. Offline: MockTransport or loopback only."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Dict, List, Optional

import httpx
import pytest

from proagent_os.config import get_settings
from proagent_os.professional.tools.base import ToolContext
from proagent_os.professional.tools.builtins import build_tool_registry
from proagent_os.professional.tools.mcp_client import (
    McpClientError,
    McpHttpSession,
    McpServerSpec,
    parse_mcp_server_specs,
    parse_sse_jsonrpc,
    validate_mcp_http_url,
)

PUBLIC_URL = "https://8.8.8.8/mcp"
SESSION_ID = "sess-test-1"

TOOLS_PAGE_1 = [
    {
        "name": "ping",
        "description": "Return pong.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    }
]
TOOLS_PAGE_2 = [
    {
        "name": "echo",
        "description": "Echo text.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    }
]


def _jsonrpc_result(msg_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


class FakeStreamableHttp:
    """In-memory MCP Streamable HTTP endpoint for MockTransport."""

    def __init__(
        self,
        *,
        sse: bool = False,
        paginate: bool = False,
        session_id: Optional[str] = SESSION_ID,
        protocol_version: str = "2025-11-25",
        initialized_status: int = 202,
        expire_once: bool = False,
        redirect_to: Optional[str] = None,
    ) -> None:
        self.sse = sse
        self.paginate = paginate
        self.session_id = session_id
        self.protocol_version = protocol_version
        self.initialized_status = initialized_status
        self.expire_once = expire_once
        self.redirect_to = redirect_to
        self.requests: List[httpx.Request] = []
        self.initialize_count = 0
        self.deleted = False
        self._expired = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.redirect_to:
            return httpx.Response(302, headers={"Location": self.redirect_to})
        if request.method == "DELETE":
            self.deleted = True
            return httpx.Response(405)
        payload = json.loads(request.content.decode("utf-8") or "{}")
        method = payload.get("method")
        if method == "notifications/initialized":
            return httpx.Response(self.initialized_status)
        msg_id = payload.get("id")
        if method == "initialize":
            self.initialize_count += 1
            headers = {}
            if self.session_id:
                headers["MCP-Session-Id"] = self.session_id
            body = _jsonrpc_result(
                msg_id,
                {
                    "protocolVersion": self.protocol_version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fake-http", "version": "0.0.1"},
                },
            )
            return self._respond(body, headers=headers)
        if (
            self.expire_once
            and not self._expired
            and request.headers.get("mcp-session-id") == self.session_id
            and method != "initialize"
        ):
            self._expired = True
            return httpx.Response(404, json={"error": "session expired"})
        if method == "tools/list":
            params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
            if self.paginate and not params.get("cursor"):
                body = _jsonrpc_result(msg_id, {"tools": TOOLS_PAGE_1, "nextCursor": "page-2"})
            elif self.paginate:
                body = _jsonrpc_result(msg_id, {"tools": TOOLS_PAGE_2})
            else:
                body = _jsonrpc_result(msg_id, {"tools": TOOLS_PAGE_1 + TOOLS_PAGE_2})
            return self._respond(body)
        if method == "tools/call":
            params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
            name = params.get("name")
            arguments = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            if name == "echo":
                text = str(arguments.get("text") or "")
            else:
                text = "pong-http"
            body = _jsonrpc_result(
                msg_id,
                {"content": [{"type": "text", "text": text}], "isError": False},
            )
            return self._respond(body)
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": "missing"}},
        )

    def _respond(self, body: Dict[str, Any], headers: Optional[Dict[str, str]] = None) -> httpx.Response:
        extra = dict(headers or {})
        if self.sse:
            raw = json.dumps(body, separators=(",", ":"))
            comma = raw.find(",")
            first, second = (raw[: comma + 1], raw[comma + 1 :]) if comma != -1 else (raw, "")
            stream = (
                ": keep-alive\n"
                "\n"
                "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{\"n\":1}}\n"
                "\n"
                f"data: {first}\n"
                f"data: {second}\n"
                "\n"
            )
            extra["Content-Type"] = "text/event-stream"
            return httpx.Response(200, headers=extra, content=stream.encode("utf-8"))
        extra["Content-Type"] = "application/json"
        return httpx.Response(200, headers=extra, json=body)


class SplitTransport(httpx.BaseTransport, httpx.AsyncBaseTransport):
    """Sync handler for startup; optional async delay on tools/call."""

    def __init__(
        self,
        sync_handler: Callable[[httpx.Request], httpx.Response],
        *,
        call_delay_s: float = 0.0,
    ) -> None:
        self.sync_handler = sync_handler
        self.call_delay_s = call_delay_s

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self.sync_handler(request)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8") or "{}")
        if payload.get("method") == "tools/call" and self.call_delay_s > 0:
            await asyncio.sleep(self.call_delay_s)
        return self.sync_handler(request)


def _spec(**extra: Any) -> McpServerSpec:
    values = {
        "name": "remote",
        "transport": "streamable_http",
        "url": PUBLIC_URL,
        "headers": {"Authorization": "Bearer secret-token"},
    }
    values.update(extra)
    return McpServerSpec(**values)


def _session(fake: FakeStreamableHttp, **extra: Any) -> McpHttpSession:
    return McpHttpSession(_spec(**extra), timeout_s=5.0, transport=httpx.MockTransport(fake.handler))


def test_parse_mixed_stdio_and_streamable_http_and_invalid_url() -> None:
    specs = parse_mcp_server_specs(
        json.dumps(
            [
                {"name": "local", "command": "python", "args": ["server.py"]},
                {
                    "name": "remote",
                    "url": "https://mcp.example.com/mcp",
                    "headers": {"Authorization": "Bearer abc"},
                },
                {"name": "alias", "transport": "http", "url": "https://mcp.example.com/v1"},
                {"name": "bad", "transport": "streamable_http", "url": "file:///tmp/mcp"},
                {"name": "missing", "transport": "streamable_http"},
            ]
        )
    )
    assert [item.name for item in specs] == ["local", "remote", "alias"]
    assert specs[0].transport == "stdio"
    assert specs[0].command == "python"
    assert specs[1].transport == "streamable_http"
    assert specs[1].url == "https://mcp.example.com/mcp"
    assert specs[1].headers["Authorization"] == "Bearer abc"
    assert specs[1].allow_private_url is False
    assert specs[2].transport == "streamable_http"


def test_json_initialize_list_pagination_and_call() -> None:
    fake = FakeStreamableHttp(paginate=True)
    session = _session(fake)
    try:
        session.start()
        tools = session.list_tools()
        assert [item["name"] for item in tools] == ["ping", "echo"]
        payload = asyncio.run(session.call_tool("echo", {"text": "hello-http"}))
        assert payload["content"][0]["text"] == "hello-http"
        methods = [json.loads(req.content.decode("utf-8")).get("method") for req in fake.requests]
        assert methods[:3] == ["initialize", "notifications/initialized", "tools/list"]
        assert "tools/call" in methods
    finally:
        session.close()
    assert fake.deleted is True


def test_sse_multiline_comments_and_notifications() -> None:
    fake = FakeStreamableHttp(sse=True)
    session = _session(fake)
    try:
        session.start()
        tools = session.list_tools()
        assert [item["name"] for item in tools] == ["ping", "echo"]
        payload = asyncio.run(session.call_tool("ping", {}))
        assert payload["content"][0]["text"] == "pong-http"
    finally:
        session.close()

    parsed = parse_sse_jsonrpc(
        ": comment\n"
        "\n"
        "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/message\"}\n"
        "\n"
        "data: {\"jsonrpc\":\"2.0\",\"id\":7,\n"
        "data: \"result\":{\"ok\":true}}\n"
        "\n",
        7,
    )
    assert parsed == {"ok": True}


def test_protocol_headers_session_round_trip_and_custom_headers() -> None:
    fake = FakeStreamableHttp()
    session = _session(fake)
    try:
        session.start()
        session.list_tools()
        asyncio.run(session.call_tool("ping", {}))
    finally:
        session.close()

    by_method: Dict[str, httpx.Request] = {}
    for request in fake.requests:
        if request.method == "DELETE":
            by_method["DELETE"] = request
            continue
        body = json.loads(request.content.decode("utf-8"))
        by_method[str(body.get("method"))] = request

    init = by_method["initialize"]
    assert init.headers["content-type"].startswith("application/json")
    assert "application/json" in init.headers["accept"]
    assert "text/event-stream" in init.headers["accept"]
    assert init.headers["mcp-protocol-version"] == "2025-11-25"
    assert init.headers["mcp-method"] == "initialize"
    assert "mcp-name" not in init.headers
    assert "mcp-session-id" not in init.headers
    assert init.headers["authorization"] == "Bearer secret-token"

    listed = by_method["tools/list"]
    assert listed.headers["mcp-session-id"] == SESSION_ID
    assert listed.headers["mcp-method"] == "tools/list"
    assert listed.headers["mcp-protocol-version"] == "2025-11-25"
    assert "mcp-name" not in listed.headers

    called = by_method["tools/call"]
    assert called.headers["mcp-method"] == "tools/call"
    assert called.headers["mcp-name"] == "ping"
    assert called.headers["mcp-session-id"] == SESSION_ID

    deleted = by_method["DELETE"]
    assert deleted.headers["mcp-session-id"] == SESSION_ID


def test_session_404_reinitializes_once() -> None:
    fake = FakeStreamableHttp(expire_once=True)
    session = _session(fake)
    try:
        session.start()
        tools = session.list_tools()
        assert tools
        assert fake.initialize_count == 2
    finally:
        session.close()


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/mcp",
        "http://localhost/mcp",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.1/mcp",
        "file:///tmp/mcp.sock",
    ],
)
def test_ssrf_blocks_private_and_non_http_urls(url: str) -> None:
    with pytest.raises(McpClientError):
        validate_mcp_http_url(url, allow_private_url=False)


def test_ssrf_allows_loopback_when_opted_in() -> None:
    assert validate_mcp_http_url("http://127.0.0.1:9/mcp", allow_private_url=True).startswith("http://")


def test_ssrf_rejects_redirects_by_default() -> None:
    fake = FakeStreamableHttp(redirect_to="http://169.254.169.254/")
    session = _session(fake)
    try:
        with pytest.raises(McpClientError, match="redirect"):
            session.start()
    finally:
        session.close()
    assert all(req.url.host == "8.8.8.8" for req in fake.requests)


def test_private_url_server_is_skipped_without_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_MCP_ENABLED", "true")
    monkeypatch.setenv(
        "PROAGENT_MCP_SERVERS",
        json.dumps([{"name": "localhttp", "url": "http://127.0.0.1:9/mcp"}]),
    )
    get_settings.cache_clear()
    registry = build_tool_registry()
    try:
        assert registry.get("mcp_localhttp_ping") is None
        assert registry.get("clock") is not None
    finally:
        registry.close()


@pytest.mark.asyncio
async def test_registry_invoke_http_tool_timeout_and_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeStreamableHttp()
    transport = SplitTransport(fake.handler, call_delay_s=0.4)
    monkeypatch.setattr(
        "proagent_os.professional.tools.mcp_client._TEST_HTTP_TRANSPORT",
        transport,
    )
    monkeypatch.setenv("PROAGENT_MCP_ENABLED", "true")
    monkeypatch.setenv("PROAGENT_MCP_CALL_TIMEOUT_S", "5")
    monkeypatch.setenv("PROAGENT_TOOL_TIMEOUT_S", "0.05")
    monkeypatch.setenv(
        "PROAGENT_MCP_SERVERS",
        json.dumps(
            [
                {
                    "name": "remote",
                    "transport": "streamable_http",
                    "url": PUBLIC_URL,
                    "require_approval": True,
                    "approval_tools": ["echo"],
                }
            ]
        ),
    )
    get_settings.cache_clear()
    registry = build_tool_registry()
    try:
        ping = registry.get("mcp_remote_ping")
        echo = registry.get("mcp_remote_echo")
        assert ping is not None and ping.requires_human_approval is True
        assert echo is not None and echo.requires_human_approval is True
        timed = await registry.invoke("mcp_remote_ping", {}, ToolContext(tenant_id="ten_http"))
        assert timed.ok is False
        assert timed.output["error"] == "tool_timeout"
    finally:
        registry.close()


@pytest.mark.asyncio
async def test_registry_invoke_http_tool_succeeds_under_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeStreamableHttp()
    monkeypatch.setattr(
        "proagent_os.professional.tools.mcp_client._TEST_HTTP_TRANSPORT",
        httpx.MockTransport(fake.handler),
    )
    monkeypatch.setenv("PROAGENT_MCP_ENABLED", "true")
    monkeypatch.setenv("PROAGENT_MCP_CALL_TIMEOUT_S", "5")
    monkeypatch.setenv(
        "PROAGENT_MCP_SERVERS",
        json.dumps(
            [
                {
                    "name": "remote",
                    "url": PUBLIC_URL,
                    "approval_tools": ["echo"],
                }
            ]
        ),
    )
    get_settings.cache_clear()
    registry = build_tool_registry()
    try:
        ping = registry.get("mcp_remote_ping")
        echo = registry.get("mcp_remote_echo")
        assert ping is not None and ping.requires_human_approval is False
        assert echo is not None and echo.requires_human_approval is True
        result = await registry.invoke("mcp_remote_ping", {}, ToolContext(tenant_id="ten_http"))
        assert result.ok is True
        assert result.output["text"] == "pong-http"
    finally:
        registry.close()


def test_http_session_respects_expired_deadline() -> None:
    fake = FakeStreamableHttp()
    session = _session(fake)
    try:
        session.start()
        with pytest.raises(McpClientError, match="deadline expired"):
            asyncio.run(session.call_tool("ping", {}, deadline=0.0))
    finally:
        session.close()
