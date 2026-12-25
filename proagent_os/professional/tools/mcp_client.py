"""Opt-in MCP client. Not a host, and not used unless enabled.

Speaks newline-delimited JSON-RPC (MCP stdio, protocol ``2024-11-05``) to
local subprocesses, and Streamable HTTP (protocol ``2025-11-25``, with
``2026-07-28`` header compatibility) to a single MCP endpoint. Discovered
tools are ordinary ``Tool`` instances on the existing ``ToolRegistry``.
Legacy HTTP+SSE, resources, prompts, sampling, OAuth, and
``tools/listChanged`` are not implemented.

The child inherits the process environment. ``env`` on a server entry adds or
overrides keys. This is not a sandbox and not a secret store. The command is
an argv list (never a shell). HTTP ``headers`` may carry credentials and are
never logged. Streamable HTTP blocks loopback and private addresses unless
the server entry sets ``allow_private_url``. Sessions are process-wide: every
tenant that is allowed to call the tool shares that subprocess or HTTP
session.

Remote tools stay ungated unless the server entry sets ``require_approval``
or lists the remote name in ``approval_tools``, or the process-wide
``PROAGENT_TOOL_APPROVAL_REQUIRED`` policy matches the registry name. A gated
tool reuses the existing task-run HITL pause and execute-once receipt. Invalid
approval fields skip that server and do not stop startup.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import re
import select
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlparse

import httpx

from proagent_os import __version__
from proagent_os.professional.tools.base import (
    ActionPreview,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
)

logger = logging.getLogger("proagent.mcp")

PROTOCOL_VERSION = "2024-11-05"
HTTP_PROTOCOL_VERSION = "2025-11-25"
_MAX_SERVERS = 8
_MAX_ARGS = 32
_MAX_ENV = 32
_MAX_HEADERS = 32
_MAX_APPROVAL_TOOLS = 64
_MAX_TEXT = 8000
_MAX_LINE = 1_000_000
_MAX_SESSION_ID = 256
_SERVER_PART = 24
_REMOTE_PART = 35
_UNSAFE = re.compile(r"[^A-Za-z0-9_]+")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_HTTP_TRANSPORTS = frozenset({"streamable_http", "http", "streamable-http"})
_ACCEPT = "application/json, text/event-stream"
_MISSING = object()

# Tests may assign an httpx transport so Streamable HTTP stays offline.
# Production leaves this None.
_TEST_HTTP_TRANSPORT: Optional[httpx.BaseTransport] = None


class McpClientError(Exception):
    """An MCP session failed. The tool is skipped or the call returns an observation."""


@dataclass
class McpServerSpec:
    name: str
    command: str = ""
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    cwd: Optional[str] = None
    transport: str = "stdio"
    url: str = ""
    headers: Dict[str, str] = field(default_factory=dict)
    allow_private_url: bool = False
    # When True, every tool from this server pauses for human approval.
    require_approval: bool = False
    # Remote tool names (as advertised by tools/list) that pause. Unioned
    # with require_approval. Empty and require_approval false: no extra gate.
    approval_tools: frozenset[str] = field(default_factory=frozenset)

    def tool_requires_approval(self, remote_name: str) -> bool:
        if self.require_approval:
            return True
        return remote_name in self.approval_tools


McpSession = Union["McpStdioSession", "McpHttpSession"]


def registry_tool_name(server: str, remote: str) -> Optional[str]:
    """Map a server + remote tool to ``mcp_{server}_{tool}`` (max 64 chars)."""
    server_part = _UNSAFE.sub("_", server).strip("_")[:_SERVER_PART]
    remote_part = _UNSAFE.sub("_", remote).strip("_")[:_REMOTE_PART]
    if not server_part or not remote_part:
        return None
    name = f"mcp_{server_part}_{remote_part}"
    if len(name) > 64 or _NAME.fullmatch(name) is None:
        return None
    return name


def parse_mcp_server_specs(raw: str) -> List[McpServerSpec]:
    """Parse ``PROAGENT_MCP_SERVERS``. Invalid entries are skipped, not raised."""
    text = (raw or "").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        logger.warning("PROAGENT_MCP_SERVERS is not valid JSON (%s)", exc.msg)
        return []
    if not isinstance(data, list):
        logger.warning("PROAGENT_MCP_SERVERS must be a JSON array")
        return []
    if len(data) > _MAX_SERVERS:
        logger.warning("PROAGENT_MCP_SERVERS lists %s servers; using the first %s", len(data), _MAX_SERVERS)
        data = data[:_MAX_SERVERS]
    specs: List[McpServerSpec] = []
    for index, item in enumerate(data):
        spec = _parse_one(index, item)
        if spec is not None:
            specs.append(spec)
    return specs


def _parse_one(index: int, item: Any) -> Optional[McpServerSpec]:
    label = f"PROAGENT_MCP_SERVERS[{index}]"
    if not isinstance(item, dict):
        logger.warning("%s is not an object; skipping", label)
        return None
    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        logger.warning("%s is missing a name; skipping", label)
        return None
    name = name.strip()
    transport = _infer_transport(item)
    if transport is None:
        logger.warning("MCP server %s transport is not usable; skipping", name)
        return None
    if registry_tool_name(name, "tool") is None:
        logger.warning("MCP server %s name cannot be used in a tool prefix; skipping", name)
        return None
    approval = _parse_approval(name, item)
    if approval is None:
        return None
    require_approval, approval_tools = approval
    if transport == "streamable_http":
        return _parse_http_spec(name, item, require_approval, approval_tools)
    if transport != "stdio":
        logger.warning("MCP server %s transport %r is not implemented; skipping", name, transport)
        return None
    return _parse_stdio_spec(name, item, require_approval, approval_tools)


def _infer_transport(item: Dict[str, Any]) -> Optional[str]:
    raw = item.get("transport")
    command = item.get("command")
    url = item.get("url")
    has_command = isinstance(command, str) and bool(command.strip())
    has_url = isinstance(url, str) and bool(url.strip())
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if has_url and not has_command:
            return "streamable_http"
        return "stdio"
    if not isinstance(raw, str):
        return None
    transport = raw.strip().lower()
    if transport in _HTTP_TRANSPORTS:
        return "streamable_http"
    return transport


def _parse_stdio_spec(
    name: str,
    item: Dict[str, Any],
    require_approval: bool,
    approval_tools: frozenset[str],
) -> Optional[McpServerSpec]:
    command = item.get("command")
    if not isinstance(command, str) or not command.strip() or "\x00" in command:
        logger.warning("MCP server %s is missing a command; skipping", name)
        return None
    raw_args = item.get("args", [])
    if raw_args is None:
        raw_args = []
    if not isinstance(raw_args, list) or len(raw_args) > _MAX_ARGS:
        logger.warning("MCP server %s args must be a list of at most %s strings", name, _MAX_ARGS)
        return None
    args: List[str] = []
    for arg in raw_args:
        if not isinstance(arg, str) or "\x00" in arg:
            logger.warning("MCP server %s has a non-string arg; skipping", name)
            return None
        args.append(arg)
    env = _parse_env(name, item.get("env"))
    if env is None:
        return None
    cwd_raw = item.get("cwd")
    cwd: Optional[str] = None
    if cwd_raw is not None:
        if not isinstance(cwd_raw, str) or not cwd_raw.strip() or "\x00" in cwd_raw:
            logger.warning("MCP server %s cwd must be a path string; skipping", name)
            return None
        cwd = cwd_raw
    return McpServerSpec(
        name=name,
        command=command.strip(),
        args=args,
        env=env,
        cwd=cwd,
        transport="stdio",
        require_approval=require_approval,
        approval_tools=approval_tools,
    )


def _parse_http_spec(
    name: str,
    item: Dict[str, Any],
    require_approval: bool,
    approval_tools: frozenset[str],
) -> Optional[McpServerSpec]:
    url = item.get("url")
    if not isinstance(url, str) or not url.strip() or "\x00" in url:
        logger.warning("MCP server %s is missing a url; skipping", name)
        return None
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        logger.warning("MCP server %s url must be an http(s) endpoint; skipping", name)
        return None
    headers = _parse_headers(name, item.get("headers"))
    if headers is None:
        return None
    allow_private = False
    if "allow_private_url" in item:
        flag = item.get("allow_private_url")
        if not isinstance(flag, bool):
            logger.warning("MCP server %s allow_private_url must be a boolean; skipping", name)
            return None
        allow_private = flag
    return McpServerSpec(
        name=name,
        transport="streamable_http",
        url=url,
        headers=headers,
        allow_private_url=allow_private,
        require_approval=require_approval,
        approval_tools=approval_tools,
    )


def _parse_headers(name: str, raw: Any) -> Optional[Dict[str, str]]:
    if raw is None:
        return {}
    if not isinstance(raw, dict) or len(raw) > _MAX_HEADERS:
        logger.warning("MCP server %s headers must be an object of at most %s strings", name, _MAX_HEADERS)
        return None
    headers: Dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip() or "\x00" in key or "\r" in key or "\n" in key:
            logger.warning("MCP server %s has an unusable header name; skipping", name)
            return None
        if not isinstance(value, str) or "\x00" in value or "\r" in value or "\n" in value:
            logger.warning("MCP server %s has a non-string header value; skipping", name)
            return None
        headers[key.strip()] = value
    return headers


def _parse_approval(name: str, item: Dict[str, Any]) -> Optional[tuple[bool, frozenset[str]]]:
    """Read require_approval / approval_tools. Invalid values skip the server."""
    require_approval = False
    if "require_approval" in item:
        flag = item.get("require_approval")
        if not isinstance(flag, bool):
            logger.warning(
                "MCP server %s require_approval must be a boolean; skipping",
                name,
            )
            return None
        require_approval = flag
    if "approval_tools" not in item:
        return require_approval, frozenset()
    raw_tools = item.get("approval_tools")
    if not isinstance(raw_tools, list) or len(raw_tools) > _MAX_APPROVAL_TOOLS:
        logger.warning(
            "MCP server %s approval_tools must be a list of at most %s strings; skipping",
            name,
            _MAX_APPROVAL_TOOLS,
        )
        return None
    names: set[str] = set()
    for remote in raw_tools:
        if not isinstance(remote, str) or not remote.strip() or "\x00" in remote:
            logger.warning(
                "MCP server %s approval_tools has a non-string or empty name; skipping",
                name,
            )
            return None
        names.add(remote.strip())
    return require_approval, frozenset(names)


def _parse_env(name: str, raw: Any) -> Optional[Dict[str, str]]:
    if raw is None:
        return {}
    if not isinstance(raw, dict) or len(raw) > _MAX_ENV:
        logger.warning("MCP server %s env must be an object of at most %s strings", name, _MAX_ENV)
        return None
    env: Dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key or "\x00" in key or "=" in key:
            logger.warning("MCP server %s env key is not usable; skipping the server", name)
            return None
        if not isinstance(value, str) or "\x00" in value:
            logger.warning("MCP server %s env has a non-string entry; skipping the server", name)
            return None
        env[key] = value
    return env


class McpStdioSession:
    """One stdio MCP session. ``call_tool`` is safe to run from a worker thread."""

    def __init__(self, spec: McpServerSpec, *, timeout_s: float) -> None:
        self.spec = spec
        self.timeout_s = timeout_s
        self.proc: Optional[subprocess.Popen[bytes]] = None
        self._closed = False
        self._next_id = 1
        self._stdout_buf = bytearray()
        self._io_lock = threading.Lock()
        self._state_lock = threading.Lock()

    def start(self) -> None:
        self._spawn()
        try:
            self._initialize()
        except Exception:
            self.close()
            raise

    def list_tools(self) -> List[Dict[str, Any]]:
        tools: List[Dict[str, Any]] = []
        cursor: Optional[str] = None
        for _ in range(5):
            params: Dict[str, Any] = {}
            if cursor:
                params["cursor"] = cursor
            result = self._request("tools/list", params)
            if not isinstance(result, dict):
                raise McpClientError(f"MCP server {self.spec.name!r} tools/list result was not an object")
            batch = result.get("tools") or []
            if isinstance(batch, list):
                tools.extend(item for item in batch if isinstance(item, dict))
            nxt = result.get("nextCursor")
            if not isinstance(nxt, str) or not nxt:
                break
            cursor = nxt
        return tools

    def call_tool(
        self,
        name: str,
        arguments: Dict[str, Any],
        *,
        cancel: Optional[threading.Event] = None,
        deadline: Optional[float] = None,
    ) -> Any:
        return self._request(
            "tools/call",
            {"name": name, "arguments": arguments},
            cancel=cancel,
            deadline=deadline,
        )

    def close(self) -> None:
        with self._state_lock:
            proc = self.proc
            self.proc = None
            self._closed = True
        if proc is None:
            return
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    proc.kill()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    def _spawn(self) -> None:
        env = os.environ.copy()
        env.update(self.spec.env)
        try:
            self.proc = subprocess.Popen(
                [self.spec.command, *self.spec.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=self.spec.cwd,
                env=env,
                bufsize=0,
                start_new_session=True,
                shell=False,
            )
        except (OSError, ValueError) as exc:
            # ValueError: Popen rejects an env key that contains '='.
            raise McpClientError(f"failed to start MCP server {self.spec.name!r}: {exc}") from exc

    def _initialize(self) -> None:
        result = self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "proagent-os", "version": __version__},
            },
        )
        if not isinstance(result, dict):
            raise McpClientError(f"MCP server {self.spec.name!r} initialize result was not an object")
        self._notify("notifications/initialized")

    def _notify(self, method: str) -> None:
        with self._io_lock:
            self._write({"jsonrpc": "2.0", "method": method})

    def _aborted_before_send(
        self,
        *,
        cancel: Optional[threading.Event],
        deadline: Optional[float],
    ) -> Optional[str]:
        if cancel is not None and cancel.is_set():
            return f"MCP server {self.spec.name!r} call cancelled before send"
        if deadline is not None and time.monotonic() >= deadline:
            return f"MCP server {self.spec.name!r} call deadline expired before send"
        return None

    def _request(
        self,
        method: str,
        params: Optional[Dict[str, Any]],
        *,
        cancel: Optional[threading.Event] = None,
        deadline: Optional[float] = None,
    ) -> Any:
        with self._io_lock:
            # A waiter cancelled by ToolRegistry.invoke may still be queued on
            # this lock. Check after acquire and before stdin so a timed-out
            # call never writes a late JSON-RPC request.
            aborted = self._aborted_before_send(cancel=cancel, deadline=deadline)
            if aborted:
                raise McpClientError(aborted)
            msg_id = self._next_id
            self._next_id += 1
            body: Dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id, "method": method}
            if params is not None:
                body["params"] = params
            self._write(body)
            skipped = 0
            while True:
                msg = self._read_json()
                if not isinstance(msg, dict):
                    raise McpClientError(f"MCP server {self.spec.name!r} sent a non-object message")
                if msg.get("id") != msg_id:
                    skipped += 1
                    if skipped > 50:
                        raise McpClientError(
                            f"MCP server {self.spec.name!r} sent too many unrelated messages"
                        )
                    continue
                if "error" in msg:
                    err = msg.get("error")
                    message = err.get("message") if isinstance(err, dict) else str(err)
                    raise McpClientError(f"{method} failed: {message}")
                if "result" not in msg:
                    raise McpClientError(f"{method} returned no result")
                return msg["result"]

    def _write(self, msg: Dict[str, Any]) -> None:
        with self._state_lock:
            proc = self.proc
            closed = self._closed
        if closed or proc is None or proc.stdin is None:
            raise McpClientError(f"MCP server {self.spec.name!r} is not running")
        data = json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        try:
            proc.stdin.write(data)
            proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise McpClientError(f"MCP server {self.spec.name!r} write failed: {exc}") from exc

    def _read_json(self) -> Any:
        line = self._read_line()
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise McpClientError(f"MCP server {self.spec.name!r} sent invalid JSON") from exc

    def _read_line(self) -> str:
        deadline = time.monotonic() + self.timeout_s
        while True:
            nl = self._stdout_buf.find(b"\n")
            if nl != -1:
                raw = bytes(self._stdout_buf[:nl])
                del self._stdout_buf[: nl + 1]
                return raw.decode("utf-8", errors="replace").strip()
            if len(self._stdout_buf) > _MAX_LINE:
                raise McpClientError(f"MCP server {self.spec.name!r} message exceeded 1MB")
            with self._state_lock:
                proc = self.proc
                closed = self._closed
            if closed or proc is None or proc.stdout is None:
                raise McpClientError(f"MCP server {self.spec.name!r} is not running")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise McpClientError(f"timed out waiting for MCP server {self.spec.name!r}")
            try:
                fd = proc.stdout.fileno()
                readable, _, _ = select.select([fd], [], [], remaining)
                if not readable:
                    raise McpClientError(f"timed out waiting for MCP server {self.spec.name!r}")
                chunk = os.read(fd, 65536)
            except (OSError, ValueError) as exc:
                raise McpClientError(f"MCP server {self.spec.name!r} read failed: {exc}") from exc
            if not chunk:
                code = proc.poll()
                raise McpClientError(f"MCP server {self.spec.name!r} closed stdout (returncode={code})")
            self._stdout_buf.extend(chunk)


def _ip_is_blocked(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    mapped = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) else None
    if mapped is not None:
        return _ip_is_blocked(mapped)
    return bool(
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
        or ip.is_reserved
    )


def _host_header(hostname: str, port: Optional[int], scheme: str) -> str:
    try:
        literal = ipaddress.ip_address(hostname)
        host = f"[{hostname}]" if literal.version == 6 else hostname
    except ValueError:
        host = hostname
    default = 443 if scheme == "https" else 80
    if port and port != default:
        return f"{host}:{port}"
    return host


def resolve_mcp_http_connect_ip(url: str, *, allow_private_url: bool = False) -> str:
    """Resolve ``url`` and return one address that is safe to connect to.

    Unless ``allow_private_url`` is true, every resolved address must be
    public. The returned IP is what the HTTP client should dial so a later
    DNS change cannot redirect the socket to a private host.
    """
    text = (url or "").strip()
    parsed = urlparse(text)
    if parsed.scheme not in ("http", "https"):
        raise McpClientError("MCP HTTP url scheme must be http or https")
    host = parsed.hostname
    if not host:
        raise McpClientError("MCP HTTP url is missing a host")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    addresses: List[str] = []
    if literal is not None:
        addresses.append(str(literal))
    else:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise McpClientError(f"MCP HTTP url host could not be resolved: {exc}") from exc
        for info in infos:
            sockaddr = info[4]
            if sockaddr:
                addresses.append(str(sockaddr[0]))
    if not addresses:
        raise McpClientError("MCP HTTP url host could not be resolved")
    chosen: Optional[str] = None
    for raw in addresses:
        try:
            resolved = ipaddress.ip_address(raw)
        except ValueError as exc:
            raise McpClientError("MCP HTTP url resolved to an unusable address") from exc
        if not allow_private_url and _ip_is_blocked(resolved):
            raise McpClientError("MCP HTTP url host is not a public address")
        if chosen is None:
            chosen = str(resolved)
    if chosen is None:
        raise McpClientError("MCP HTTP url host could not be resolved")
    return chosen


def validate_mcp_http_url(url: str, *, allow_private_url: bool = False) -> str:
    """Return a usable MCP HTTP URL or raise ``McpClientError``.

    Scheme must be http or https. Unless ``allow_private_url`` is true, the
    host must not be (or resolve to) a loopback, private, link-local,
    multicast, unspecified, or reserved address. Header values are not part
    of this check and are never logged here.
    """
    text = (url or "").strip()
    resolve_mcp_http_connect_ip(text, allow_private_url=allow_private_url)
    return text


def pin_mcp_http_request(request: httpx.Request, *, allow_private_url: bool) -> httpx.Request:
    """Rewrite ``request`` to a validated IP while keeping Host and TLS SNI."""
    original_host = request.url.host
    if not original_host:
        raise McpClientError("MCP HTTP url is missing a host")
    connect_ip = resolve_mcp_http_connect_ip(str(request.url), allow_private_url=allow_private_url)
    parsed = urlparse(str(request.url))
    headers = httpx.Headers(request.headers)
    headers["Host"] = _host_header(original_host, parsed.port, parsed.scheme)
    extensions = dict(request.extensions)
    extensions["sni_hostname"] = original_host
    return httpx.Request(
        method=request.method,
        url=request.url.copy_with(host=connect_ip),
        headers=headers,
        stream=request.stream,
        extensions=extensions,
    )


class SsrfSafeTransport(httpx.BaseTransport):
    """Sync transport that dials only addresses that pass the SSRF policy."""

    def __init__(
        self,
        *,
        allow_private_url: bool,
        inner: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.allow_private_url = allow_private_url
        self._inner = inner if inner is not None else httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._inner.handle_request(
            pin_mcp_http_request(request, allow_private_url=self.allow_private_url)
        )

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if callable(close):
            close()


class SsrfSafeAsyncTransport(httpx.AsyncBaseTransport):
    """Async transport that dials only addresses that pass the SSRF policy."""

    def __init__(
        self,
        *,
        allow_private_url: bool,
        inner: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.allow_private_url = allow_private_url
        self._inner = inner if inner is not None else httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._inner.handle_async_request(
            pin_mcp_http_request(request, allow_private_url=self.allow_private_url)
        )

    async def aclose(self) -> None:
        close = getattr(self._inner, "aclose", None)
        if callable(close):
            await close()


def _header_value(headers: httpx.Headers, name: str) -> Optional[str]:
    value = headers.get(name)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _content_type(headers: httpx.Headers) -> str:
    raw = headers.get("content-type") or ""
    return raw.split(";", 1)[0].strip().lower()


def _safe_session_id(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    if len(raw) > _MAX_SESSION_ID:
        return None
    if any(ord(ch) < 0x21 or ord(ch) > 0x7E for ch in raw):
        return None
    return raw


class _SseJsonRpcParser:
    """Incremental SSE reader that stops at the JSON-RPC response for ``msg_id``."""

    def __init__(self, msg_id: Any) -> None:
        self.msg_id = msg_id
        self.data_lines: List[str] = []
        self.skipped = 0
        self.result: Any = None
        self.matched = False

    def feed_line(self, raw_line: str) -> bool:
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if line.startswith(":"):
            return False
        if line == "":
            return self._flush()
        if line.startswith("data:"):
            self.data_lines.append(line[5:].lstrip(" "))
        return False

    def finish(self) -> Any:
        if self.matched:
            return self.result
        if self._flush():
            return self.result
        raise McpClientError("MCP HTTP SSE stream ended without a matching JSON-RPC response")

    def _flush(self) -> bool:
        if not self.data_lines:
            return False
        blob = "\n".join(self.data_lines)
        self.data_lines.clear()
        if not blob.strip():
            return False
        try:
            msg = json.loads(blob)
        except json.JSONDecodeError:
            return False
        if not isinstance(msg, dict):
            return False
        if msg.get("id") != self.msg_id:
            self.skipped += 1
            if self.skipped > 50:
                raise McpClientError("MCP HTTP server sent too many unrelated messages")
            return False
        if "error" in msg:
            err = msg.get("error")
            message = err.get("message") if isinstance(err, dict) else str(err)
            raise McpClientError(f"JSON-RPC failed: {message}")
        if "result" not in msg:
            raise McpClientError("JSON-RPC returned no result")
        self.result = msg["result"]
        self.matched = True
        return True


def parse_sse_jsonrpc(payload: str, msg_id: Any) -> Any:
    """Read SSE frames until the JSON-RPC response matching ``msg_id``."""
    parser = _SseJsonRpcParser(msg_id)
    for raw_line in payload.splitlines():
        if parser.feed_line(raw_line):
            return parser.result
    return parser.finish()


def _http_transport_error(server: str, exc: Exception) -> McpClientError:
    return McpClientError(f"MCP server {server!r} HTTP request failed: {exc}")


def _jsonrpc_result(msg: Any, method: str, server: str) -> Any:
    if not isinstance(msg, dict):
        raise McpClientError(f"MCP server {server!r} sent a non-object message")
    if "error" in msg:
        err = msg.get("error")
        message = err.get("message") if isinstance(err, dict) else str(err)
        raise McpClientError(f"{method} failed: {message}")
    if "result" not in msg:
        raise McpClientError(f"{method} returned no result")
    return msg["result"]


class McpHttpSession:
    """One Streamable HTTP MCP session.

    Startup (``initialize`` / ``tools/list``) uses a sync ``httpx.Client`` so
    ``attach_mcp_servers`` can run from the existing sync registry builder.
    ``call_tool`` is async and uses ``httpx.AsyncClient`` so
    ``ToolRegistry.invoke`` can cancel an in-flight POST.
    """

    def __init__(
        self,
        spec: McpServerSpec,
        *,
        timeout_s: float,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.spec = spec
        self.timeout_s = timeout_s
        self._transport = transport if transport is not None else _TEST_HTTP_TRANSPORT
        self._closed = False
        self._next_id = 1
        self._id_lock = threading.Lock()
        self.protocol_version = HTTP_PROTOCOL_VERSION
        self.session_id: Optional[str] = None
        self._initialized = False

    def start(self) -> None:
        validate_mcp_http_url(self.spec.url, allow_private_url=self.spec.allow_private_url)
        try:
            self._initialize_sync()
        except Exception:
            self.close()
            raise

    def list_tools(self) -> List[Dict[str, Any]]:
        tools: List[Dict[str, Any]] = []
        cursor: Optional[str] = None
        for _ in range(5):
            params: Dict[str, Any] = {}
            if cursor:
                params["cursor"] = cursor
            result = self._request_sync("tools/list", params)
            if not isinstance(result, dict):
                raise McpClientError(f"MCP server {self.spec.name!r} tools/list result was not an object")
            batch = result.get("tools") or []
            if isinstance(batch, list):
                tools.extend(item for item in batch if isinstance(item, dict))
            nxt = result.get("nextCursor")
            if not isinstance(nxt, str) or not nxt:
                break
            cursor = nxt
        return tools

    async def call_tool(
        self,
        name: str,
        arguments: Dict[str, Any],
        *,
        deadline: Optional[float] = None,
    ) -> Any:
        return await self._request_async(
            "tools/call",
            {"name": name, "arguments": arguments},
            mcp_name=name,
            deadline=deadline,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        session_id = self.session_id
        self.session_id = None
        if not session_id or not self.spec.url:
            return
        try:
            validate_mcp_http_url(self.spec.url, allow_private_url=self.spec.allow_private_url)
        except McpClientError:
            return
        headers = self._base_headers(method=None, mcp_name=None, include_session=False)
        headers["MCP-Session-Id"] = session_id
        try:
            with self._sync_client(timeout_s=min(self.timeout_s, 5.0)) as client:
                client.delete(self.spec.url, headers=headers)
        except Exception:
            logger.debug("MCP server %s session DELETE failed", self.spec.name)

    def _initialize_sync(self) -> None:
        result = self._request_sync(
            "initialize",
            {
                "protocolVersion": HTTP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "proagent-os", "version": __version__},
            },
            capture_session=True,
        )
        if not isinstance(result, dict):
            raise McpClientError(f"MCP server {self.spec.name!r} initialize result was not an object")
        negotiated = result.get("protocolVersion")
        if isinstance(negotiated, str) and negotiated.strip():
            self.protocol_version = negotiated.strip()
        self._notify_sync("notifications/initialized")
        self._initialized = True

    def _notify_sync(self, method: str) -> None:
        body = {"jsonrpc": "2.0", "method": method}
        headers = self._base_headers(method=method, mcp_name=None, include_session=True)
        status = self._post_sync_status(headers, body, timeout_s=self.timeout_s)
        if status not in (200, 202, 204):
            raise McpClientError(
                f"MCP server {self.spec.name!r} {method} returned HTTP {status}"
            )

    def _request_sync(
        self,
        method: str,
        params: Optional[Dict[str, Any]],
        *,
        mcp_name: Optional[str] = None,
        capture_session: bool = False,
        retried: bool = False,
    ) -> Any:
        msg_id = self._alloc_id()
        body: Dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id, "method": method}
        if params is not None:
            body["params"] = params
        headers = self._base_headers(method=method, mcp_name=mcp_name, include_session=not capture_session)
        status, resp_headers, result = self._post_sync_rpc(
            headers, body, method, msg_id, timeout_s=self.timeout_s
        )
        if status == 404 and self.session_id and not capture_session:
            if retried:
                raise McpClientError(f"MCP server {self.spec.name!r} session expired")
            self._reinitialize_sync()
            return self._request_sync(
                method,
                params,
                mcp_name=mcp_name,
                capture_session=False,
                retried=True,
            )
        if capture_session:
            assigned = _safe_session_id(_header_value(resp_headers, "mcp-session-id"))
            if assigned:
                self.session_id = assigned
        if status >= 400 or result is _MISSING:
            self._raise_http_status(method, status)
        return result

    async def _request_async(
        self,
        method: str,
        params: Optional[Dict[str, Any]],
        *,
        mcp_name: Optional[str] = None,
        deadline: Optional[float] = None,
        retried: bool = False,
    ) -> Any:
        if self._closed:
            raise McpClientError(f"MCP server {self.spec.name!r} is not running")
        timeout_s = self._budget(deadline)
        msg_id = self._alloc_id()
        body: Dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id, "method": method}
        if params is not None:
            body["params"] = params
        headers = self._base_headers(method=method, mcp_name=mcp_name, include_session=True)
        status, _resp_headers, result = await self._post_async_rpc(
            headers, body, method, msg_id, timeout_s=timeout_s
        )
        if status == 404 and self.session_id:
            if retried:
                raise McpClientError(f"MCP server {self.spec.name!r} session expired")
            await self._reinitialize_async(deadline=deadline)
            return await self._request_async(
                method,
                params,
                mcp_name=mcp_name,
                deadline=deadline,
                retried=True,
            )
        if status >= 400 or result is _MISSING:
            self._raise_http_status(method, status)
        return result

    def _reinitialize_sync(self) -> None:
        self.session_id = None
        self._initialized = False
        self._initialize_sync()

    async def _reinitialize_async(self, *, deadline: Optional[float]) -> None:
        self.session_id = None
        self._initialized = False
        timeout_s = self._budget(deadline)
        msg_id = self._alloc_id()
        body = {
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": "initialize",
            "params": {
                "protocolVersion": HTTP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "proagent-os", "version": __version__},
            },
        }
        headers = self._base_headers(method="initialize", mcp_name=None, include_session=False)
        status, resp_headers, result = await self._post_async_rpc(
            headers, body, "initialize", msg_id, timeout_s=timeout_s
        )
        assigned = _safe_session_id(_header_value(resp_headers, "mcp-session-id"))
        if assigned:
            self.session_id = assigned
        if status >= 400 or result is _MISSING:
            self._raise_http_status("initialize", status)
        if not isinstance(result, dict):
            raise McpClientError(f"MCP server {self.spec.name!r} initialize result was not an object")
        negotiated = result.get("protocolVersion")
        if isinstance(negotiated, str) and negotiated.strip():
            self.protocol_version = negotiated.strip()
        note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        note_headers = self._base_headers(
            method="notifications/initialized", mcp_name=None, include_session=True
        )
        note_status = await self._post_async_status(
            note_headers, note, timeout_s=self._budget(deadline)
        )
        if note_status not in (200, 202, 204):
            raise McpClientError(
                f"MCP server {self.spec.name!r} notifications/initialized returned HTTP {note_status}"
            )
        self._initialized = True

    def _raise_http_status(self, method: str, status: int) -> None:
        if 300 <= status < 400:
            raise McpClientError(
                f"MCP server {self.spec.name!r} returned HTTP redirect {status}"
            )
        raise McpClientError(
            f"MCP server {self.spec.name!r} {method} returned HTTP {status}"
        )

    def _post_sync_status(self, headers: Dict[str, str], body: Dict[str, Any], *, timeout_s: float) -> int:
        try:
            with self._sync_client(timeout_s=timeout_s) as client:
                with client.stream("POST", self.spec.url, headers=headers, json=body) as response:
                    self._drain_limited(response.iter_bytes())
                    if response.is_redirect:
                        raise McpClientError(
                            f"MCP server {self.spec.name!r} returned HTTP redirect {response.status_code}"
                        )
                    return response.status_code
        except McpClientError:
            raise
        except httpx.HTTPError as exc:
            raise _http_transport_error(self.spec.name, exc) from exc

    async def _post_async_status(
        self, headers: Dict[str, str], body: Dict[str, Any], *, timeout_s: float
    ) -> int:
        try:
            async with self._async_client(timeout_s=timeout_s) as client:
                async with client.stream("POST", self.spec.url, headers=headers, json=body) as response:
                    await self._adrain_limited(response.aiter_bytes())
                    if response.is_redirect:
                        raise McpClientError(
                            f"MCP server {self.spec.name!r} returned HTTP redirect {response.status_code}"
                        )
                    return response.status_code
        except McpClientError:
            raise
        except httpx.HTTPError as exc:
            raise _http_transport_error(self.spec.name, exc) from exc

    def _post_sync_rpc(
        self,
        headers: Dict[str, str],
        body: Dict[str, Any],
        method: str,
        msg_id: Any,
        *,
        timeout_s: float,
    ) -> tuple[int, httpx.Headers, Any]:
        try:
            with self._sync_client(timeout_s=timeout_s) as client:
                with client.stream("POST", self.spec.url, headers=headers, json=body) as response:
                    if response.status_code == 404:
                        return response.status_code, response.headers, _MISSING
                    result = self._read_stream_sync(response, method, msg_id)
                    return response.status_code, response.headers, result
        except McpClientError:
            raise
        except httpx.HTTPError as exc:
            raise _http_transport_error(self.spec.name, exc) from exc

    async def _post_async_rpc(
        self,
        headers: Dict[str, str],
        body: Dict[str, Any],
        method: str,
        msg_id: Any,
        *,
        timeout_s: float,
    ) -> tuple[int, httpx.Headers, Any]:
        try:
            async with self._async_client(timeout_s=timeout_s) as client:
                async with client.stream("POST", self.spec.url, headers=headers, json=body) as response:
                    if response.status_code == 404:
                        return response.status_code, response.headers, _MISSING
                    result = await self._read_stream_async(response, method, msg_id)
                    return response.status_code, response.headers, result
        except McpClientError:
            raise
        except httpx.HTTPError as exc:
            raise _http_transport_error(self.spec.name, exc) from exc

    def _read_stream_sync(self, response: httpx.Response, method: str, msg_id: Any) -> Any:
        self._check_stream_headers(response, method)
        ctype = _content_type(response.headers)
        if ctype == "text/event-stream":
            try:
                return self._read_sse_sync(response, msg_id)
            except McpClientError as exc:
                raise McpClientError(f"{method} failed: {exc}") from exc
        raw = self._collect_bytes(response.iter_bytes())
        return self._parse_json_body(raw, method, msg_id)

    async def _read_stream_async(self, response: httpx.Response, method: str, msg_id: Any) -> Any:
        self._check_stream_headers(response, method)
        ctype = _content_type(response.headers)
        if ctype == "text/event-stream":
            try:
                return await self._read_sse_async(response, msg_id)
            except McpClientError as exc:
                raise McpClientError(f"{method} failed: {exc}") from exc
        raw = await self._acollect_bytes(response.aiter_bytes())
        return self._parse_json_body(raw, method, msg_id)

    def _check_stream_headers(self, response: httpx.Response, method: str) -> None:
        if response.is_redirect:
            raise McpClientError(
                f"MCP server {self.spec.name!r} returned HTTP redirect {response.status_code}"
            )
        if response.status_code >= 400:
            raise McpClientError(
                f"MCP server {self.spec.name!r} {method} returned HTTP {response.status_code}"
            )
        ctype = _content_type(response.headers)
        if ctype and ctype not in ("application/json", "text/event-stream"):
            raise McpClientError(
                f"MCP server {self.spec.name!r} {method} returned unsupported content type"
            )

    def _parse_json_body(self, raw: bytes, method: str, msg_id: Any) -> Any:
        text = raw.decode("utf-8", errors="replace")
        try:
            msg = json.loads(text) if text.strip() else None
        except json.JSONDecodeError as exc:
            raise McpClientError(f"MCP server {self.spec.name!r} sent invalid JSON") from exc
        if isinstance(msg, dict) and "id" in msg and msg.get("id") != msg_id:
            raise McpClientError(f"MCP server {self.spec.name!r} {method} response id did not match")
        return _jsonrpc_result(msg, method, self.spec.name)

    def _read_sse_sync(self, response: httpx.Response, msg_id: Any) -> Any:
        parser = _SseJsonRpcParser(msg_id)
        buf = bytearray()
        total = 0
        for chunk in response.iter_bytes():
            total += len(chunk)
            if total > _MAX_LINE:
                raise McpClientError(f"MCP server {self.spec.name!r} message exceeded 1MB")
            buf.extend(chunk)
            if self._feed_sse_buffer(parser, buf):
                return parser.result
        if buf:
            parser.feed_line(buf.decode("utf-8", errors="replace"))
        return parser.finish()

    async def _read_sse_async(self, response: httpx.Response, msg_id: Any) -> Any:
        parser = _SseJsonRpcParser(msg_id)
        buf = bytearray()
        total = 0
        async for chunk in response.aiter_bytes():
            total += len(chunk)
            if total > _MAX_LINE:
                raise McpClientError(f"MCP server {self.spec.name!r} message exceeded 1MB")
            buf.extend(chunk)
            if self._feed_sse_buffer(parser, buf):
                return parser.result
        if buf:
            parser.feed_line(buf.decode("utf-8", errors="replace"))
        return parser.finish()

    def _feed_sse_buffer(self, parser: _SseJsonRpcParser, buf: bytearray) -> bool:
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                return False
            line = bytes(buf[:nl]).decode("utf-8", errors="replace")
            del buf[: nl + 1]
            if parser.feed_line(line):
                return True

    def _collect_bytes(self, chunks: Any) -> bytes:
        buf = bytearray()
        for chunk in chunks:
            buf.extend(chunk)
            if len(buf) > _MAX_LINE:
                raise McpClientError(f"MCP server {self.spec.name!r} message exceeded 1MB")
        return bytes(buf)

    async def _acollect_bytes(self, chunks: Any) -> bytes:
        buf = bytearray()
        async for chunk in chunks:
            buf.extend(chunk)
            if len(buf) > _MAX_LINE:
                raise McpClientError(f"MCP server {self.spec.name!r} message exceeded 1MB")
        return bytes(buf)

    def _drain_limited(self, chunks: Any) -> None:
        self._collect_bytes(chunks)

    async def _adrain_limited(self, chunks: Any) -> None:
        await self._acollect_bytes(chunks)

    def _base_headers(
        self,
        *,
        method: Optional[str],
        mcp_name: Optional[str],
        include_session: bool,
    ) -> Dict[str, str]:
        headers: Dict[str, str] = dict(self.spec.headers)
        headers["Content-Type"] = "application/json"
        headers["Accept"] = _ACCEPT
        headers["MCP-Protocol-Version"] = self.protocol_version
        if method:
            headers["Mcp-Method"] = method
        if mcp_name:
            headers["Mcp-Name"] = mcp_name
        if include_session and self.session_id:
            headers["MCP-Session-Id"] = self.session_id
        return headers

    def _budget(self, deadline: Optional[float]) -> float:
        budget = float(self.timeout_s)
        if deadline is not None:
            remaining = float(deadline) - time.monotonic()
            if remaining <= 0:
                raise McpClientError(f"MCP server {self.spec.name!r} call deadline expired before send")
            budget = min(budget, remaining)
        return max(budget, 0.001)

    def _alloc_id(self) -> int:
        with self._id_lock:
            msg_id = self._next_id
            self._next_id += 1
            return msg_id

    def _client_kwargs(self, timeout_s: float) -> Dict[str, Any]:
        return {
            "timeout": httpx.Timeout(timeout_s),
            "follow_redirects": False,
        }

    def _sync_client(self, *, timeout_s: float) -> httpx.Client:
        kwargs = self._client_kwargs(timeout_s)
        if self._transport is not None:
            kwargs["transport"] = self._transport
        else:
            kwargs["transport"] = SsrfSafeTransport(allow_private_url=self.spec.allow_private_url)
        return httpx.Client(**kwargs)

    def _async_client(self, *, timeout_s: float) -> httpx.AsyncClient:
        kwargs = self._client_kwargs(timeout_s)
        if self._transport is not None:
            kwargs["transport"] = self._transport
        else:
            kwargs["transport"] = SsrfSafeAsyncTransport(allow_private_url=self.spec.allow_private_url)
        return httpx.AsyncClient(**kwargs)


class McpProxyTool(Tool):
    """One remote MCP tool, invoked through ``ToolRegistry`` like a builtin."""

    requires_human_approval = False

    def __init__(
        self,
        *,
        registry_name: str,
        description: str,
        parameters: Dict[str, Any],
        session: McpSession,
        remote_name: str,
        requires_human_approval: bool = False,
    ) -> None:
        self.name = registry_name
        self.description = description
        self.parameters = parameters
        self._session = session
        self._remote_name = remote_name
        spec = getattr(session, "spec", None)
        self._server_name = str(getattr(spec, "name", "") or "")
        # Instance flag: per-server require_approval / approval_tools. The
        # global PROAGENT_TOOL_APPROVAL_REQUIRED policy may set this later.
        self.requires_human_approval = bool(requires_human_approval)

    async def preview(
        self, args: Dict[str, Any], ctx: ToolContext
    ) -> Optional[ActionPreview | Dict[str, Any]]:
        """Read-only summary of a remote MCP call. Does not invoke tools/call."""
        del ctx
        payload = args if isinstance(args, dict) else {}
        server = self._server_name or "unknown"
        remote = self._remote_name or self.name
        summary = f"Remote MCP tool {remote} on server {server}"
        fields: Dict[str, Any] = {
            "mcp_server": server,
            "mcp_tool": remote,
            "registry_name": self.name,
        }
        for key, value in payload.items():
            if key in fields:
                continue
            fields[str(key)] = value
        return ActionPreview(
            summary=summary,
            risk_level="high",
            reversible=None,
            fields=fields,
            source="tool",
        )

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        # process-wide session; tenant id is not forwarded
        deadline = ctx.extras.get("_invoke_deadline_monotonic")
        if not isinstance(deadline, (int, float)):
            deadline = time.monotonic() + float(self._session.timeout_s)
        if isinstance(self._session, McpHttpSession):
            try:
                payload = await self._session.call_tool(
                    self._remote_name,
                    dict(arguments or {}),
                    deadline=float(deadline),
                )
            except asyncio.CancelledError:
                raise
            except McpClientError as exc:
                return ToolResult(ok=False, output=None, error=str(exc))
            return _tool_result(payload)
        cancel = threading.Event()
        try:
            payload = await asyncio.to_thread(
                self._session.call_tool,
                self._remote_name,
                dict(arguments or {}),
                cancel=cancel,
                deadline=float(deadline),
            )
        except asyncio.CancelledError:
            # wait_for / outer cancel stops awaiting the worker, not the
            # thread. Set the flag so a call still queued on _io_lock does
            # not write after invoke has already returned.
            cancel.set()
            raise
        except McpClientError as exc:
            return ToolResult(ok=False, output=None, error=str(exc))
        return _tool_result(payload)


def _tool_result(payload: Any) -> ToolResult:
    if not isinstance(payload, dict):
        return ToolResult(ok=False, output=None, error="MCP tools/call result was not an object")
    is_error = bool(payload.get("isError"))
    content = payload.get("content")
    blocks = content if isinstance(content, list) else []
    safe_blocks: List[Dict[str, Any]] = []
    texts: List[str] = []
    for block in blocks[:8]:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            piece = str(block.get("text") or "")
            if len(piece) > _MAX_TEXT:
                piece = piece[: _MAX_TEXT - 3] + "..."
            safe_blocks.append({"type": "text", "text": piece})
            texts.append(piece)
        else:
            safe_blocks.append({"type": str(block.get("type") or "unknown"), "omitted": True})
    text = "\n".join(texts)
    if len(text) > _MAX_TEXT:
        text = text[: _MAX_TEXT - 3] + "..."
    output: Dict[str, Any] = {"text": text, "content": safe_blocks}
    if "structuredContent" in payload:
        structured = payload.get("structuredContent")
        try:
            raw = json.dumps(structured, ensure_ascii=False, default=str)
        except TypeError:
            raw = ""
        if raw and len(raw) <= _MAX_TEXT:
            output["structured"] = structured
    if is_error:
        return ToolResult(ok=False, output=output, error=text or "MCP tool error")
    return ToolResult(ok=True, output=output, error=None)


def _parameters(schema: Any) -> Dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}, "additionalProperties": True}
    if schema.get("type") not in (None, "object"):
        return {"type": "object", "properties": {}, "additionalProperties": True}
    out = dict(schema)
    out["type"] = "object"
    if not isinstance(out.get("properties"), dict):
        out["properties"] = {}
    return out


def _description(server: str, remote: str, raw: Any) -> str:
    if isinstance(raw, str) and raw.strip():
        text = " ".join(raw.split())
    else:
        text = f"MCP tool {remote} from server {server}"
    if len(text) > 1024:
        text = text[:1021] + "..."
    return f"[mcp:{server}] {text}"


def attach_mcp_servers(registry: ToolRegistry, settings: Any) -> int:
    """Start configured MCP servers and register their tools.

    Failures are logged and that server is skipped. Returns how many tools
    were registered. ``registry.close()`` stops subprocesses and HTTP sessions.
    """
    if not getattr(settings, "mcp_enabled", False):
        return 0
    specs = parse_mcp_server_specs(getattr(settings, "mcp_servers", "") or "")
    if not specs:
        logger.info("PROAGENT_MCP_ENABLED is set and no MCP servers were registered")
        return 0
    timeout_s = float(getattr(settings, "mcp_call_timeout_s", 15.0))
    open_sessions: List[McpSession] = []
    added = 0
    try:
        for spec in specs:
            session: McpSession
            if spec.transport == "streamable_http":
                session = McpHttpSession(spec, timeout_s=timeout_s)
            else:
                session = McpStdioSession(spec, timeout_s=timeout_s)
            try:
                session.start()
                remote_tools = session.list_tools()
            except McpClientError as exc:
                logger.warning("MCP server %s unavailable: %s", spec.name, exc)
                session.close()
                continue
            count = _register_remote_tools(registry, session, remote_tools)
            if count == 0:
                session.close()
                continue
            open_sessions.append(session)
            added += count
            logger.info("MCP server %s registered %s tool(s)", spec.name, count)
    except Exception:
        for session in open_sessions:
            session.close()
        raise
    if open_sessions:
        registry.add_closer(lambda sessions=list(open_sessions): _close_sessions(sessions))
    return added


def _register_remote_tools(
    registry: ToolRegistry,
    session: McpSession,
    remote_tools: List[Dict[str, Any]],
) -> int:
    added = 0
    seen: set[str] = set()
    for item in remote_tools:
        remote = item.get("name")
        if not isinstance(remote, str) or not remote.strip():
            continue
        remote = remote.strip()
        reg_name = registry_tool_name(session.spec.name, remote)
        if reg_name is None:
            logger.warning("MCP tool %s/%s skipped; name is not usable", session.spec.name, remote)
            continue
        if reg_name in seen or registry.get(reg_name) is not None:
            logger.warning("MCP tool %s skipped; name already registered", reg_name)
            continue
        seen.add(reg_name)
        tool = McpProxyTool(
            registry_name=reg_name,
            description=_description(session.spec.name, remote, item.get("description")),
            parameters=_parameters(item.get("inputSchema")),
            session=session,
            remote_name=remote,
            requires_human_approval=session.spec.tool_requires_approval(remote),
        )
        registry.register(tool)
        added += 1
    return added


def _close_sessions(sessions: List[McpSession]) -> None:
    for session in sessions:
        try:
            session.close()
        except Exception:
            logger.exception("failed to close MCP server %s", session.spec.name)
