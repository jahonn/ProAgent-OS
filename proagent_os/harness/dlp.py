"""Opt-in per-tenant PII redaction and sensitive-data scrubbing.

Tenants without an enabled ``dlp_policies`` row keep historical harness
behavior: no scanning, no extra audit events, and no payload changes.

Detectors are stdlib-only and biased toward precision. Credit-card matches
must pass the Luhn check so random long identifiers do not fire. Scan
results, audit events, and OpenTelemetry attributes record detector names
and counts only — never the matched secret or PII text.
"""

from __future__ import annotations

import logging
import re
import threading
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from proagent_os.db import dumps, get_db, loads, utcnow

logger = logging.getLogger("proagent.dlp")

MODE_REDACT = "redact"
MODE_PSEUDONYMIZE = "pseudonymize"
MODE_WARN = "warn"
MODE_BLOCK = "block"
VALID_MODES = frozenset({MODE_REDACT, MODE_PSEUDONYMIZE, MODE_WARN, MODE_BLOCK})

SURFACE_LLM_INPUT = "llm_input"
SURFACE_TOOL_OUTPUT = "tool_output"
SURFACE_AUDIT_LOG = "audit_log"
SURFACE_WEBHOOK = "webhook"
VALID_SCOPES = (
    SURFACE_LLM_INPUT,
    SURFACE_TOOL_OUTPUT,
    SURFACE_AUDIT_LOG,
    SURFACE_WEBHOOK,
)
VALID_SCOPE_SET = frozenset(VALID_SCOPES)
DEFAULT_SCOPES: Tuple[str, ...] = VALID_SCOPES

DETECTOR_EMAIL = "email"
DETECTOR_PHONE = "phone"
DETECTOR_CREDIT_CARD = "credit_card"
DETECTOR_SSN = "ssn"
DETECTOR_API_KEY = "api_key"
DETECTOR_IP_ADDRESS = "ip_address"
BUILTIN_DETECTORS: Tuple[str, ...] = (
    DETECTOR_EMAIL,
    DETECTOR_PHONE,
    DETECTOR_CREDIT_CARD,
    DETECTOR_SSN,
    DETECTOR_API_KEY,
    DETECTOR_IP_ADDRESS,
)
BUILTIN_DETECTOR_SET = frozenset(BUILTIN_DETECTORS)
# ip_address stays off unless the tenant selects it, so infra tasks keep
# ordinary IPv4 literals.
DEFAULT_DETECTORS: Tuple[str, ...] = (
    DETECTOR_EMAIL,
    DETECTOR_PHONE,
    DETECTOR_CREDIT_CARD,
    DETECTOR_SSN,
    DETECTOR_API_KEY,
)

MAX_CUSTOM_RULES = 32
MAX_CUSTOM_NAME_LEN = 64
MAX_CUSTOM_PATTERN_LEN = 256
MAX_CUSTOM_REPLACEMENT_LEN = 128
MAX_SCAN_CHARS = 200_000
SCAN_OVERLAP_CHARS = 4096
MAX_CUSTOM_MATCHES = 10_000
MAX_BRACE_REPEAT = 256
_CUSTOM_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_NESTED_QUANTIFIER_RE = re.compile(
    r"\((?:[^()\\]|\\.)*[+*](?:[^()\\]|\\.)*\)[+*{]"
)

EVENT_DLP_DETECTED = "dlp.detected"
EVENT_DLP_BLOCKED = "dlp.blocked"
EVENT_DLP_POLICY_UPDATED = "dlp.policy.updated"
EVENT_DLP_POLICY_DELETED = "dlp.policy.deleted"
_DLP_AUDIT_EVENTS = frozenset(
    {
        EVENT_DLP_DETECTED,
        EVENT_DLP_BLOCKED,
        EVENT_DLP_POLICY_UPDATED,
        EVENT_DLP_POLICY_DELETED,
    }
)

_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9._%+-]{1,64}@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,24}"
    r"(?![A-Za-z0-9._%+-])"
)
_SSN_RE = re.compile(r"(?<!\d)(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)")
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]*?){13,19}(?!\d)")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:"
    r"\+1[\s.-]?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}"
    r"|\+86[\s.-]?1[3-9]\d{9}"
    r"|\+[2-9]\d{0,2}[\s.-]?\d{6,12}"
    r"|\(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{4}"
    r"|\d{3}[\s.-]\d{3}[\s.-]\d{4}"
    r"|1[3-9]\d{9}"
    r")(?!\d)"
)
_IPV4_RE = re.compile(
    r"(?<!\d)(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?!\d)"
)
_API_KEY_RES: Tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.DOTALL),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{16,}"),
    re.compile(r"\bsk-proj-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgho_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
)

_policy_cache: Dict[str, "DlpPolicy"] = {}
_policy_lock = threading.Lock()
_dlp_session: ContextVar[Optional["DlpSession"]] = ContextVar(
    "proagent_dlp_session", default=None
)
_audit_guard: ContextVar[bool] = ContextVar("proagent_dlp_audit_guard", default=False)


class DlpError(ValueError):
    """Invalid DLP policy or custom rule."""


class DlpScanLimitError(RuntimeError):
    """Raised when a scan cannot finish without leaving unscanned matches."""


class DlpBlockedError(RuntimeError):
    """Raised when a tenant DLP policy is in ``block`` mode and matches fire."""

    def __init__(
        self,
        *,
        surface: str,
        detectors: Sequence[str],
        match_count: int,
        mode: str = MODE_BLOCK,
    ) -> None:
        self.surface = str(surface or "")
        self.detectors = tuple(sorted({str(item) for item in detectors if item}))
        self.match_count = int(match_count or 0)
        self.mode = str(mode or MODE_BLOCK)
        summary = ", ".join(self.detectors) if self.detectors else "unknown"
        super().__init__(
            f"DLP blocked {self.surface or 'payload'}: "
            f"{self.match_count} match(es) [{summary}]"
        )

    def public_detail(self) -> Dict[str, Any]:
        return {
            "error": "dlp_blocked",
            "surface": self.surface,
            "mode": self.mode,
            "match_count": self.match_count,
            "detectors": list(self.detectors),
        }


@dataclass(frozen=True)
class CustomRule:
    name: str
    pattern: str
    replacement: str = ""
    compiled: re.Pattern[str] = field(repr=False, compare=False, default=re.compile(r"$^"))

    def as_dict(self) -> Dict[str, str]:
        payload = {"name": self.name, "pattern": self.pattern}
        if self.replacement:
            payload["replacement"] = self.replacement
        return payload


@dataclass(frozen=True)
class DlpPolicy:
    tenant_id: str
    enabled: bool = False
    mode: str = MODE_REDACT
    detectors: Tuple[str, ...] = DEFAULT_DETECTORS
    custom_rules: Tuple[CustomRule, ...] = ()
    scopes: Tuple[str, ...] = DEFAULT_SCOPES
    updated_at: str = ""

    def as_public_dict(self) -> Dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "enabled": bool(self.enabled),
            "mode": self.mode,
            "detectors": list(self.detectors),
            "custom_rules": [rule.as_dict() for rule in self.custom_rules],
            "scopes": list(self.scopes),
            "updated_at": self.updated_at,
        }


@dataclass
class DlpScanResult:
    match_count: int = 0
    detectors_triggered: List[str] = field(default_factory=list)
    blocked: bool = False
    mode: str = MODE_REDACT
    surface: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "match_count": int(self.match_count),
            "detectors_triggered": list(self.detectors_triggered),
            "blocked": bool(self.blocked),
            "mode": self.mode,
            "surface": self.surface,
        }


@dataclass
class _Match:
    start: int
    end: int
    detector: str
    value: str
    replacement: str = ""


class DlpSession:
    """In-memory per-run mapping for ``pseudonymize`` referential consistency."""

    def __init__(self, tenant_id: str, policy: Optional[DlpPolicy] = None) -> None:
        self.tenant_id = str(tenant_id or "")
        self.policy = policy
        self._forward: Dict[Tuple[str, str], str] = {}
        self._reverse: Dict[str, str] = {}
        self._counts: Dict[str, int] = {}

    def placeholder_for(self, detector: str, value: str) -> str:
        key = (str(detector), str(value))
        existing = self._forward.get(key)
        if existing:
            return existing
        label = _detector_label(detector)
        nxt = self._counts.get(label, 0) + 1
        self._counts[label] = nxt
        token = f"<{label}_{nxt}>"
        self._forward[key] = token
        self._reverse[token] = str(value)
        return token

    def restore(self, text: str) -> str:
        """Replace placeholders with original values. Never persisted."""
        if not text or not self._reverse:
            return text
        out = str(text)
        for token, original in sorted(
            self._reverse.items(), key=lambda item: len(item[0]), reverse=True
        ):
            out = out.replace(token, original)
        return out


def available_detectors() -> List[Dict[str, Any]]:
    return [
        {
            "id": DETECTOR_EMAIL,
            "description": "Email addresses",
            "default": True,
        },
        {
            "id": DETECTOR_PHONE,
            "description": "International, US, and CN phone numbers",
            "default": True,
        },
        {
            "id": DETECTOR_CREDIT_CARD,
            "description": "13-19 digit payment cards validated with Luhn",
            "default": True,
        },
        {
            "id": DETECTOR_SSN,
            "description": "US Social Security numbers (XXX-XX-XXXX)",
            "default": True,
        },
        {
            "id": DETECTOR_API_KEY,
            "description": "Common API keys, bearer tokens, and PEM private keys",
            "default": True,
        },
        {
            "id": DETECTOR_IP_ADDRESS,
            "description": "IPv4 addresses (off unless selected)",
            "default": False,
        },
    ]


def default_policy(tenant_id: str) -> DlpPolicy:
    return DlpPolicy(tenant_id=str(tenant_id or ""), enabled=False)


def invalidate_policy_cache(tenant_id: str = "") -> None:
    with _policy_lock:
        if tenant_id:
            _policy_cache.pop(str(tenant_id), None)
        else:
            _policy_cache.clear()


def bind_dlp_session(session: DlpSession) -> Token[Optional[DlpSession]]:
    return _dlp_session.set(session)


def unbind_dlp_session(token: Token[Optional[DlpSession]]) -> None:
    _dlp_session.reset(token)


def current_dlp_session() -> Optional[DlpSession]:
    return _dlp_session.get()


def start_run_session(tenant_id: str) -> DlpSession:
    policy = load_policy(tenant_id)
    session = DlpSession(tenant_id, policy=policy)
    return session


def load_policy(tenant_id: str, *, db: Any = None) -> DlpPolicy:
    """Return the stored policy or the default disabled policy.

    The SQLite row is re-read on every call so API and worker processes see
    policy writes without sharing an in-memory cache. Compiled detectors are
    reused only while ``updated_at`` is unchanged.
    """
    owner = str(tenant_id or "")
    if not owner:
        return default_policy("")
    store = db if db is not None else get_db()
    try:
        row = store.fetchone("SELECT * FROM dlp_policies WHERE tenant_id=?", (owner,))
    except Exception:
        logger.exception("dlp policy lookup failed tenant_id=%s", owner)
        return default_policy(owner)
    if not row:
        invalidate_policy_cache(owner)
        return default_policy(owner)
    updated_at = str(row.get("updated_at") or "")
    with _policy_lock:
        cached = _policy_cache.get(owner)
    if cached is not None and cached.updated_at == updated_at:
        return cached
    policy = _policy_from_row(owner, row)
    with _policy_lock:
        _policy_cache[owner] = policy
    return policy


def policy_is_active(tenant_id: str, surface: str = "") -> bool:
    policy = _active_policy(tenant_id)
    if policy is None:
        return False
    if surface and surface not in policy.scopes:
        return False
    return True


def get_policy_payload(tenant_id: str) -> Dict[str, Any]:
    policy = load_policy(tenant_id)
    payload = policy.as_public_dict()
    payload["available_detectors"] = available_detectors()
    return payload


def upsert_policy(
    tenant_id: str,
    *,
    enabled: Optional[bool] = None,
    mode: Optional[str] = None,
    detectors: Optional[Sequence[str]] = None,
    custom_rules: Optional[Sequence[Mapping[str, Any]]] = None,
    scopes: Optional[Sequence[str]] = None,
    db: Any = None,
) -> DlpPolicy:
    owner = str(tenant_id or "")
    if not owner:
        raise DlpError("tenant_id is required")
    store = db if db is not None else get_db()
    found = store.fetchone("SELECT id FROM tenants WHERE id=?", (owner,))
    if found is None:
        raise KeyError(owner)
    current = load_policy(owner, db=store)
    next_enabled = current.enabled if enabled is None else bool(enabled)
    next_mode = current.mode if mode is None else _validate_mode(mode)
    next_detectors = (
        current.detectors if detectors is None else tuple(_validate_detectors(detectors))
    )
    next_rules = (
        current.custom_rules
        if custom_rules is None
        else tuple(validate_custom_rules(custom_rules))
    )
    next_scopes = current.scopes if scopes is None else tuple(_validate_scopes(scopes))
    now = utcnow()
    if detectors is None:
        stored_detectors = (
            []
            if (not current.updated_at or current.detectors == DEFAULT_DETECTORS)
            else list(current.detectors)
        )
    elif not detectors:
        stored_detectors = []
    else:
        stored_detectors = list(next_detectors)
    store_row = {
        "tenant_id": owner,
        "enabled": 1 if next_enabled else 0,
        "mode": next_mode,
        "detectors_json": dumps(stored_detectors),
        "custom_rules_json": dumps([rule.as_dict() for rule in next_rules]),
        "scopes_json": dumps(list(next_scopes)),
        "updated_at": now,
    }
    with store.connect() as conn:
        conn.execute(
            """
            INSERT INTO dlp_policies (
                tenant_id, enabled, mode, detectors_json, custom_rules_json,
                scopes_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tenant_id) DO UPDATE SET
                enabled=excluded.enabled,
                mode=excluded.mode,
                detectors_json=excluded.detectors_json,
                custom_rules_json=excluded.custom_rules_json,
                scopes_json=excluded.scopes_json,
                updated_at=excluded.updated_at
            """,
            (
                store_row["tenant_id"],
                store_row["enabled"],
                store_row["mode"],
                store_row["detectors_json"],
                store_row["custom_rules_json"],
                store_row["scopes_json"],
                store_row["updated_at"],
            ),
        )
    invalidate_policy_cache(owner)
    return load_policy(owner, db=store)


def delete_policy(tenant_id: str, *, db: Any = None) -> DlpPolicy:
    owner = str(tenant_id or "")
    store = db if db is not None else get_db()
    found = store.fetchone("SELECT id FROM tenants WHERE id=?", (owner,))
    if found is None:
        raise KeyError(owner)
    with store.connect() as conn:
        conn.execute("DELETE FROM dlp_policies WHERE tenant_id=?", (owner,))
    invalidate_policy_cache(owner)
    return default_policy(owner)


def validate_custom_rules(rules: Sequence[Any]) -> List[CustomRule]:
    if rules is None:
        return []
    if not isinstance(rules, (list, tuple)):
        raise DlpError("custom_rules must be a list")
    if len(rules) > MAX_CUSTOM_RULES:
        raise DlpError(f"custom_rules cannot exceed {MAX_CUSTOM_RULES} entries")
    compiled: List[CustomRule] = []
    seen = set()
    for index, raw in enumerate(rules):
        if not isinstance(raw, Mapping):
            raise DlpError(f"custom_rules[{index}] must be an object")
        name = str(raw.get("name") or "").strip()
        pattern = str(raw.get("pattern") or "")
        replacement = raw.get("replacement")
        replacement_text = "" if replacement is None else str(replacement)
        if not name:
            raise DlpError("custom rule name is required")
        if not _CUSTOM_NAME_RE.match(name):
            raise DlpError(
                "custom rule name must match [A-Za-z0-9._-]{1,64}"
            )
        if name in seen:
            raise DlpError(f"duplicate custom rule name: {name}")
        seen.add(name)
        if not pattern:
            raise DlpError(f"custom rule {name!r} pattern is required")
        if len(pattern) > MAX_CUSTOM_PATTERN_LEN:
            raise DlpError(
                f"custom rule {name!r} pattern exceeds {MAX_CUSTOM_PATTERN_LEN} characters"
            )
        if len(replacement_text) > MAX_CUSTOM_REPLACEMENT_LEN:
            raise DlpError(
                f"custom rule {name!r} replacement exceeds {MAX_CUSTOM_REPLACEMENT_LEN} characters"
            )
        if _NESTED_QUANTIFIER_RE.search(pattern) or _custom_pattern_unsafe(pattern):
            raise DlpError(f"custom rule {name!r} pattern is not allowed")
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise DlpError(f"custom rule {name!r} pattern is invalid") from exc
        compiled.append(
            CustomRule(
                name=name,
                pattern=pattern,
                replacement=replacement_text,
                compiled=regex,
            )
        )
    return compiled


def luhn_ok(digits: str) -> bool:
    """Return True when ``digits`` satisfies the Luhn checksum."""
    text = "".join(ch for ch in str(digits) if ch.isdigit())
    if len(text) < 13 or len(text) > 19:
        return False
    total = 0
    for index, char in enumerate(reversed(text)):
        value = ord(char) - 48
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _scan_window(
    raw: str,
    enabled: Sequence[str],
    rules: Sequence[CustomRule],
    *,
    offset: int,
) -> List[_Match]:
    matches: List[_Match] = []
    enabled_set = set(enabled)
    if DETECTOR_EMAIL in enabled_set:
        matches.extend(_regex_matches(raw, _EMAIL_RE, DETECTOR_EMAIL))
    if DETECTOR_PHONE in enabled_set:
        matches.extend(_phone_matches(raw))
    if DETECTOR_CREDIT_CARD in enabled_set:
        matches.extend(_card_matches(raw))
    if DETECTOR_SSN in enabled_set:
        matches.extend(_regex_matches(raw, _SSN_RE, DETECTOR_SSN))
    if DETECTOR_API_KEY in enabled_set:
        for regex in _API_KEY_RES:
            matches.extend(_regex_matches(raw, regex, DETECTOR_API_KEY))
    if DETECTOR_IP_ADDRESS in enabled_set:
        matches.extend(_regex_matches(raw, _IPV4_RE, DETECTOR_IP_ADDRESS))
    for rule in rules:
        matches.extend(_custom_matches(raw, rule))
    if not offset:
        return matches
    return [
        _Match(
            item.start + offset,
            item.end + offset,
            item.detector,
            item.value,
            replacement=item.replacement,
        )
        for item in matches
    ]


def _custom_pattern_unsafe(pattern: str) -> bool:
    """Reject custom regex that can explode or hide matches.

    Unbounded quantified groups, backreferences, open-ended braces, and
    adjacent unbounded atom quantifiers are refused. ``ACCT-\\d{4}`` stays
    valid.
    """
    try:
        tokens = _tokenize_pattern(pattern)
    except ValueError:
        return True
    last_unbounded = False
    for kind, unbounded_group in tokens:
        if kind == "group":
            if unbounded_group:
                return True
            last_unbounded = False
            continue
        if kind == "unbounded":
            if last_unbounded:
                return True
            last_unbounded = True
            continue
        last_unbounded = False
    return False


def _tokenize_pattern(pattern: str) -> List[Tuple[str, bool]]:
    tokens: List[Tuple[str, bool]] = []
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\":
            if i + 1 >= n:
                raise ValueError("trailing escape")
            nxt = pattern[i + 1]
            if nxt in "123456789" or pattern.startswith("\\g<", i):
                raise ValueError("backreference")
            i += 2
            unbounded, i = _consume_quantifier(pattern, i)
            tokens.append(("unbounded" if unbounded else "atom", False))
            continue
        if ch == "[":
            i = _skip_char_class(pattern, i)
            unbounded, i = _consume_quantifier(pattern, i)
            tokens.append(("unbounded" if unbounded else "atom", False))
            continue
        if ch == "(":
            i = _skip_group(pattern, i)
            unbounded, i = _consume_quantifier(pattern, i)
            tokens.append(("group", unbounded))
            continue
        if ch in ")|*+?{}":
            if ch in "*+":
                raise ValueError("dangling quantifier")
            i += 1
            tokens.append(("atom", False))
            continue
        i += 1
        unbounded, i = _consume_quantifier(pattern, i)
        tokens.append(("unbounded" if unbounded else "atom", False))
    return tokens


def _consume_quantifier(pattern: str, index: int) -> Tuple[bool, int]:
    if index >= len(pattern):
        return False, index
    ch = pattern[index]
    if ch in "*+":
        index += 1
        if index < len(pattern) and pattern[index] == "?":
            index += 1
        return True, index
    if ch == "?":
        index += 1
        if index < len(pattern) and pattern[index] == "?":
            index += 1
        return False, index
    if ch != "{":
        return False, index
    close = pattern.find("}", index + 1)
    if close < 0:
        return False, index
    body = pattern[index + 1 : close]
    index = close + 1
    if index < len(pattern) and pattern[index] == "?":
        index += 1
    if not body:
        return True, index
    if "," not in body:
        try:
            count = int(body)
        except ValueError:
            return True, index
        if count > MAX_BRACE_REPEAT:
            return True, index
        return False, index
    left, right = body.split(",", 1)
    if right.strip() == "":
        return True, index
    try:
        upper = int(right)
    except ValueError:
        return True, index
    if upper > MAX_BRACE_REPEAT:
        return True, index
    return False, index


def _skip_char_class(pattern: str, index: int) -> int:
    i = index + 1
    if i < len(pattern) and pattern[i] == "^":
        i += 1
    if i < len(pattern) and pattern[i] == "]":
        i += 1
    while i < len(pattern):
        if pattern[i] == "\\":
            i += 2
            continue
        if pattern[i] == "]":
            return i + 1
        i += 1
    raise ValueError("unterminated class")


def _skip_group(pattern: str, index: int) -> int:
    i = index + 1
    depth = 1
    while i < len(pattern) and depth:
        ch = pattern[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "[":
            i = _skip_char_class(pattern, i)
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        i += 1
    if depth:
        raise ValueError("unterminated group")
    return i


def scan_text(
    text: str,
    *,
    policy: Optional[DlpPolicy] = None,
    detectors: Optional[Sequence[str]] = None,
    custom_rules: Optional[Sequence[CustomRule]] = None,
) -> List[_Match]:
    raw = "" if text is None else str(text)
    if not raw:
        return []
    enabled = list(detectors) if detectors is not None else list(
        policy.detectors if policy is not None else DEFAULT_DETECTORS
    )
    rules = list(custom_rules) if custom_rules is not None else list(
        policy.custom_rules if policy is not None else ()
    )
    if len(raw) <= MAX_SCAN_CHARS:
        return _dedupe_matches(_scan_window(raw, enabled, rules, offset=0))
    matches: List[_Match] = []
    start = 0
    while start < len(raw):
        end = min(len(raw), start + MAX_SCAN_CHARS)
        matches.extend(_scan_window(raw[start:end], enabled, rules, offset=start))
        if end >= len(raw):
            break
        start = max(start + 1, end - SCAN_OVERLAP_CHARS)
    return _dedupe_matches(matches)


def scrub_text(
    text: str,
    *,
    policy: DlpPolicy,
    mode: Optional[str] = None,
    session: Optional[DlpSession] = None,
    surface: str = "",
) -> Tuple[str, DlpScanResult]:
    raw = "" if text is None else str(text)
    chosen = _validate_mode(mode or policy.mode)
    try:
        matches = scan_text(raw, policy=policy)
    except DlpScanLimitError:
        matches = [_Match(0, len(raw), "scan_limit", raw)]
        result = _result_from_matches(matches, mode=chosen, surface=surface)
        if chosen == MODE_WARN:
            return raw, result
        if chosen == MODE_BLOCK:
            result.blocked = True
            return raw, result
        return "[REDACTED:DLP]", result
    result = _result_from_matches(matches, mode=chosen, surface=surface)
    if not matches:
        return raw, result
    if chosen == MODE_WARN:
        return raw, result
    if chosen == MODE_BLOCK:
        result.blocked = True
        return raw, result
    return _apply_matches(raw, matches, mode=chosen, session=session), result


def scrub_value(
    value: Any,
    *,
    policy: Optional[DlpPolicy] = None,
    tenant_id: str = "",
    mode: Optional[str] = None,
    session: Optional[DlpSession] = None,
    surface: str = "",
    force_redact: bool = False,
) -> Tuple[Any, DlpScanResult]:
    """Recursively scrub strings inside JSON-like values.

    Non-string scalars (ints, bools, None) are preserved. When the tenant
    policy is disabled the original value is returned unchanged.
    """
    active = policy if policy is not None else _active_policy(tenant_id)
    empty = DlpScanResult(mode=(mode or (active.mode if active else MODE_REDACT)), surface=surface)
    if active is None or not active.enabled:
        return value, empty
    if surface and surface not in active.scopes:
        return value, empty
    chosen = MODE_REDACT if force_redact else _validate_mode(mode or active.mode)
    sess = session if session is not None else current_dlp_session()
    collected: List[_Match] = []
    scrubbed = _scrub_any(
        value,
        policy=active,
        mode=chosen,
        session=sess,
        collected=collected,
    )
    result = _result_from_matches(collected, mode=chosen, surface=surface)
    if collected and chosen == MODE_BLOCK and not force_redact:
        result.blocked = True
    return scrubbed, result


def apply_surface(
    value: Any,
    *,
    tenant_id: str,
    surface: str,
    session: Optional[DlpSession] = None,
    emit: bool = True,
    task_id: str = "",
) -> Any:
    """Scrub ``value`` for one enforcement surface.

    Disabled tenants return ``value`` unchanged. ``audit_log`` and ``webhook``
    always use irreversible redact. ``block`` raises :class:`DlpBlockedError`
    on ``llm_input`` and ``tool_output``.
    """
    policy = _active_policy(tenant_id)
    if policy is None or surface not in policy.scopes:
        return value
    force_redact = surface in {SURFACE_AUDIT_LOG, SURFACE_WEBHOOK}
    scrubbed, result = scrub_value(
        value,
        policy=policy,
        tenant_id=tenant_id,
        session=session,
        surface=surface,
        force_redact=force_redact,
    )
    if result.match_count and emit:
        _emit_detection(
            tenant_id=tenant_id,
            task_id=task_id,
            result=result,
            blocked=bool(result.blocked) and not force_redact,
        )
    if result.blocked and not force_redact:
        raise DlpBlockedError(
            surface=surface,
            detectors=result.detectors_triggered,
            match_count=result.match_count,
            mode=result.mode,
        )
    if force_redact:
        return scrubbed
    if policy.mode == MODE_WARN:
        return value
    return scrubbed


def scrub_llm_messages(
    messages: Sequence[Any],
    *,
    tenant_id: str,
    session: Optional[DlpSession] = None,
    task_id: str = "",
) -> List[Any]:
    """Return copies of chat messages with DLP applied to string contents."""
    policy = _active_policy(tenant_id)
    if policy is None or SURFACE_LLM_INPUT not in policy.scopes:
        return list(messages)
    from proagent_os.llm.base import LLMMessage, ToolCall

    sess = session if session is not None else current_dlp_session()
    combined = DlpScanResult(mode=policy.mode, surface=SURFACE_LLM_INPUT)
    out: List[Any] = []
    for message in messages:
        content = getattr(message, "content", None)
        new_content = content
        if isinstance(content, str) and content:
            scrubbed, result = scrub_value(
                content,
                policy=policy,
                session=sess,
                surface=SURFACE_LLM_INPUT,
            )
            _merge_result(combined, result)
            if policy.mode != MODE_WARN and not result.blocked:
                new_content = scrubbed
        new_calls = getattr(message, "tool_calls", None)
        rebuilt_calls = new_calls
        if new_calls:
            rebuilt_calls = []
            for call in new_calls:
                args = getattr(call, "arguments", None) or {}
                scrubbed_args, result = scrub_value(
                    args,
                    policy=policy,
                    session=sess,
                    surface=SURFACE_LLM_INPUT,
                )
                _merge_result(combined, result)
                if policy.mode == MODE_WARN or result.blocked:
                    rebuilt_calls.append(call)
                else:
                    rebuilt_calls.append(
                        ToolCall(
                            id=getattr(call, "id", "") or "",
                            name=getattr(call, "name", "") or "",
                            arguments=scrubbed_args if isinstance(scrubbed_args, dict) else {},
                            raw_arguments="",
                        )
                    )
        out.append(
            LLMMessage(
                role=getattr(message, "role", "") or "",
                content=new_content,
                tool_calls=rebuilt_calls,
                tool_call_id=getattr(message, "tool_call_id", None),
                name=getattr(message, "name", None),
            )
        )
    if combined.match_count:
        _emit_detection(
            tenant_id=tenant_id,
            task_id=task_id,
            result=combined,
            blocked=combined.blocked,
        )
    if combined.blocked:
        raise DlpBlockedError(
            surface=SURFACE_LLM_INPUT,
            detectors=combined.detectors_triggered,
            match_count=combined.match_count,
            mode=combined.mode,
        )
    return out


def scrub_tool_output(
    payload: Any,
    *,
    tenant_id: str,
    session: Optional[DlpSession] = None,
    task_id: str = "",
) -> Any:
    return apply_surface(
        payload,
        tenant_id=tenant_id,
        surface=SURFACE_TOOL_OUTPUT,
        session=session,
        task_id=task_id,
    )


def scrub_audit_details(
    details: Any,
    *,
    tenant_id: str,
    event_type: str = "",
) -> Any:
    if _audit_guard.get() or str(event_type or "") in _DLP_AUDIT_EVENTS:
        return details
    policy = _active_policy(tenant_id)
    if policy is None or SURFACE_AUDIT_LOG not in policy.scopes:
        return details
    return apply_surface(
        details,
        tenant_id=tenant_id,
        surface=SURFACE_AUDIT_LOG,
        emit=True,
    )


def scrub_webhook_payload(payload: Any, *, tenant_id: str) -> Any:
    policy = _active_policy(tenant_id)
    if policy is None or SURFACE_WEBHOOK not in policy.scopes:
        return payload
    token = _audit_guard.set(True)
    try:
        return apply_surface(
            payload,
            tenant_id=tenant_id,
            surface=SURFACE_WEBHOOK,
            emit=True,
        )
    finally:
        _audit_guard.reset(token)


def dry_run_scan(
    text: str,
    *,
    tenant_id: str,
    mode: Optional[str] = None,
    detectors: Optional[Sequence[str]] = None,
    custom_rules: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    saved = load_policy(tenant_id)
    chosen_mode = _validate_mode(mode or saved.mode or MODE_REDACT)
    chosen_detectors = (
        _validate_detectors(detectors) if detectors is not None else list(saved.detectors)
    )
    rules = (
        validate_custom_rules(custom_rules)
        if custom_rules is not None
        else list(saved.custom_rules)
    )
    policy = DlpPolicy(
        tenant_id=str(tenant_id or ""),
        enabled=True,
        mode=chosen_mode,
        detectors=tuple(chosen_detectors),
        custom_rules=tuple(rules),
        scopes=DEFAULT_SCOPES,
    )
    session = DlpSession(tenant_id, policy=policy)
    redacted, result = scrub_text(
        text,
        policy=policy,
        mode=chosen_mode,
        session=session,
        surface="test",
    )
    if chosen_mode == MODE_BLOCK and result.match_count:
        result.blocked = True
        redacted = text
    elif chosen_mode == MODE_WARN:
        redacted = text
    return {
        "redacted_text": redacted,
        "match_count": result.match_count,
        "detectors_triggered": result.detectors_triggered,
        "blocked": result.blocked,
        "mode": chosen_mode,
    }


def _active_policy(tenant_id: str) -> Optional[DlpPolicy]:
    session = current_dlp_session()
    if session is not None and session.policy is not None:
        if not tenant_id or session.tenant_id == str(tenant_id):
            policy = session.policy
            return policy if policy.enabled else None
    policy = load_policy(tenant_id)
    if not policy.enabled:
        return None
    return policy


def _policy_from_row(tenant_id: str, row: Mapping[str, Any]) -> DlpPolicy:
    detectors_raw = loads(str(row.get("detectors_json") or "[]"), [])
    rules_raw = loads(str(row.get("custom_rules_json") or "[]"), [])
    scopes_raw = loads(str(row.get("scopes_json") or ""), list(DEFAULT_SCOPES))
    try:
        detectors = tuple(_validate_detectors(detectors_raw or list(DEFAULT_DETECTORS)))
    except DlpError:
        detectors = DEFAULT_DETECTORS
    if not detectors:
        detectors = DEFAULT_DETECTORS
    try:
        rules = tuple(validate_custom_rules(rules_raw if isinstance(rules_raw, list) else []))
    except DlpError:
        rules = ()
    try:
        scopes = tuple(_validate_scopes(scopes_raw or list(DEFAULT_SCOPES)))
    except DlpError:
        scopes = DEFAULT_SCOPES
    mode = str(row.get("mode") or MODE_REDACT)
    if mode not in VALID_MODES:
        mode = MODE_REDACT
    return DlpPolicy(
        tenant_id=str(tenant_id or row.get("tenant_id") or ""),
        enabled=bool(int(row.get("enabled") or 0)),
        mode=mode,
        detectors=detectors,
        custom_rules=rules,
        scopes=scopes or DEFAULT_SCOPES,
        updated_at=str(row.get("updated_at") or ""),
    )


def _validate_mode(mode: Any) -> str:
    value = str(mode or "").strip().lower()
    if value not in VALID_MODES:
        raise DlpError("mode must be redact, pseudonymize, warn, or block")
    return value


def _validate_detectors(detectors: Any) -> List[str]:
    if detectors is None:
        return list(DEFAULT_DETECTORS)
    if isinstance(detectors, str):
        parsed = loads(detectors, None)
        detectors = parsed if isinstance(parsed, list) else [detectors]
    if not isinstance(detectors, (list, tuple)):
        raise DlpError("detectors must be a list")
    if not detectors:
        return list(DEFAULT_DETECTORS)
    out: List[str] = []
    seen = set()
    for item in detectors:
        name = str(item or "").strip()
        if name not in BUILTIN_DETECTOR_SET:
            raise DlpError(f"unknown detector: {name}")
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _validate_scopes(scopes: Any) -> List[str]:
    if scopes is None:
        return list(DEFAULT_SCOPES)
    if isinstance(scopes, str):
        parsed = loads(scopes, None)
        scopes = parsed if isinstance(parsed, list) else [scopes]
    if not isinstance(scopes, (list, tuple)):
        raise DlpError("scopes must be a list")
    if not scopes:
        return list(DEFAULT_SCOPES)
    out: List[str] = []
    seen = set()
    for item in scopes:
        name = str(item or "").strip()
        if name not in VALID_SCOPE_SET:
            raise DlpError(f"unknown scope: {name}")
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _regex_matches(text: str, regex: re.Pattern[str], detector: str) -> List[_Match]:
    found: List[_Match] = []
    for match in regex.finditer(text):
        value = match.group(0)
        if not value:
            continue
        found.append(_Match(match.start(), match.end(), detector, value))
    return found


def _phone_matches(text: str) -> List[_Match]:
    found: List[_Match] = []
    for match in _PHONE_RE.finditer(text):
        value = match.group(0)
        digits = "".join(ch for ch in value if ch.isdigit())
        if len(digits) < 10 or len(digits) > 15:
            continue
        # Dates and compact ids are not phone numbers.
        if re.fullmatch(r"\d{4}[-/.]\d{2}[-/.]\d{2}", value):
            continue
        found.append(_Match(match.start(), match.end(), DETECTOR_PHONE, value))
    return found


def _card_matches(text: str) -> List[_Match]:
    found: List[_Match] = []
    for match in _CARD_RE.finditer(text):
        value = match.group(0)
        digits = "".join(ch for ch in value if ch.isdigit())
        if not luhn_ok(digits):
            continue
        found.append(_Match(match.start(), match.end(), DETECTOR_CREDIT_CARD, value))
    return found


def _custom_matches(text: str, rule: CustomRule) -> List[_Match]:
    found: List[_Match] = []
    try:
        iterator = rule.compiled.finditer(text)
    except Exception:
        return found
    detector = f"custom:{rule.name}"
    replacement = rule.replacement or f"[REDACTED:{_detector_label(rule.name)}]"
    for match in iterator:
        value = match.group(0)
        if not value:
            continue
        found.append(
            _Match(match.start(), match.end(), detector, value, replacement=replacement)
        )
        if len(found) > MAX_CUSTOM_MATCHES:
            raise DlpScanLimitError(
                f"custom rule {rule.name!r} exceeded {MAX_CUSTOM_MATCHES} matches"
            )
    return found


def _dedupe_matches(matches: Sequence[_Match]) -> List[_Match]:
    ordered = sorted(matches, key=lambda item: (item.start, -(item.end - item.start)))
    kept: List[_Match] = []
    last_end = -1
    for item in ordered:
        if item.start < last_end:
            continue
        kept.append(item)
        last_end = item.end
    return kept


def _apply_matches(
    text: str,
    matches: Sequence[_Match],
    *,
    mode: str,
    session: Optional[DlpSession],
) -> str:
    if not matches:
        return text
    pieces: List[str] = []
    cursor = 0
    sess = session
    for item in matches:
        pieces.append(text[cursor : item.start])
        pieces.append(_replacement_for(item, mode=mode, session=sess))
        cursor = item.end
    pieces.append(text[cursor:])
    return "".join(pieces)


def _replacement_for(
    match: _Match, *, mode: str, session: Optional[DlpSession]
) -> str:
    if match.replacement and mode != MODE_PSEUDONYMIZE:
        return match.replacement
    label = _detector_label(match.detector)
    if mode == MODE_PSEUDONYMIZE:
        sess = session if session is not None else current_dlp_session()
        if sess is None:
            sess = DlpSession("")
        return sess.placeholder_for(match.detector, match.value)
    if match.replacement:
        return match.replacement
    return f"[REDACTED:{label}]"


def _detector_label(detector: str) -> str:
    raw = str(detector or "MATCH")
    if raw.startswith("custom:"):
        raw = raw.split(":", 1)[1]
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_")
    return (cleaned or "MATCH").upper()


def _result_from_matches(
    matches: Sequence[_Match], *, mode: str, surface: str
) -> DlpScanResult:
    names: List[str] = []
    seen = set()
    for item in matches:
        name = item.detector
        if name not in seen:
            seen.add(name)
            names.append(name)
    return DlpScanResult(
        match_count=len(matches),
        detectors_triggered=names,
        blocked=False,
        mode=mode,
        surface=surface,
    )


def _merge_result(target: DlpScanResult, extra: DlpScanResult) -> None:
    target.match_count += extra.match_count
    for name in extra.detectors_triggered:
        if name not in target.detectors_triggered:
            target.detectors_triggered.append(name)
    target.blocked = target.blocked or extra.blocked
    if extra.mode:
        target.mode = extra.mode
    if extra.surface:
        target.surface = extra.surface


def _scrub_any(
    value: Any,
    *,
    policy: DlpPolicy,
    mode: str,
    session: Optional[DlpSession],
    collected: List[_Match],
) -> Any:
    if isinstance(value, str):
        try:
            matches = scan_text(value, policy=policy)
        except DlpScanLimitError:
            overflow = _Match(0, len(value), "scan_limit", value)
            collected.append(overflow)
            if mode in {MODE_WARN, MODE_BLOCK}:
                return value
            return "[REDACTED:DLP]"
        collected.extend(matches)
        if not matches or mode in {MODE_WARN, MODE_BLOCK}:
            return value
        return _apply_matches(value, matches, mode=mode, session=session)
    if isinstance(value, Mapping):
        return {
            key: _scrub_any(
                item, policy=policy, mode=mode, session=session, collected=collected
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _scrub_any(item, policy=policy, mode=mode, session=session, collected=collected)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _scrub_any(item, policy=policy, mode=mode, session=session, collected=collected)
            for item in value
        )
    return value


def _emit_detection(
    *,
    tenant_id: str,
    task_id: str,
    result: DlpScanResult,
    blocked: bool,
) -> None:
    _record_otel(result)
    if _audit_guard.get():
        return
    event_type = EVENT_DLP_BLOCKED if blocked else EVENT_DLP_DETECTED
    details = {
        "surface": result.surface,
        "mode": result.mode,
        "match_count": result.match_count,
        "detectors": list(result.detectors_triggered),
        "blocked": bool(blocked),
    }
    token = _audit_guard.set(True)
    try:
        from proagent_os.harness.audit import record_audit_event

        record_audit_event(
            tenant_id,
            event_type,
            task_id=task_id,
            details=details,
        )
    except Exception:
        logger.exception(
            "dlp audit emit failed tenant_id=%s surface=%s",
            tenant_id,
            result.surface,
        )
    finally:
        _audit_guard.reset(token)


def _record_otel(result: DlpScanResult) -> None:
    try:
        from proagent_os.observability.otel import current_span

        span = current_span()
        if span is None:
            return
        setter = getattr(span, "set_attribute", None)
        if setter is None:
            return
        setter("proagent.dlp.mode", result.mode)
        setter("proagent.dlp.surface", result.surface)
        setter("proagent.dlp.match_count", int(result.match_count))
        setter("proagent.dlp.detectors", ",".join(result.detectors_triggered))
    except Exception:
        logger.debug("dlp otel attribute skipped", exc_info=True)
