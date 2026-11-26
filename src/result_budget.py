"""Keep every tool result small enough for the calling model.

Scaffolded by the AgentOS MCP Builder (deterministic, not model-written).
Standard library only. Tools return ``fit_result({...})`` so no single call can
flood the agent's context: a model re-reads every tool result on every later
step of its turn, so a 200 KB result is paid for many times over.

- ``compact(obj)``          drop None/empty values, make values JSON-safe
- ``tabular(rows, cols)``   rows as ``{"columns": [...], "rows": [[...]]}``
- ``truncate_text(t, n)``   keep the head and tail of long text
- ``html_to_text(html)``    plain text from an HTML body
- ``fit_result(envelope)``  shrink a result to a character budget and say so
"""

import datetime as _dt
import decimal as _decimal
import json
import re
import uuid as _uuid
from html.parser import HTMLParser
from typing import Any, Iterable, Sequence

DEFAULT_MAX_CHARS = 16000
DEFAULT_TEXT_CHARS = 2000

# Never echoed back to the model, whatever a client library returns.
_SENSITIVE_KEYS = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "secret",
        "client_secret",
        "api_key",
        "apikey",
        "access_token",
        "refresh_token",
        "connection_string",
        "private_key",
    }
)

# Room kept for the truncation note itself.
_NOTE_RESERVE = 400


def _scalar(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, _decimal.Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
        return value.isoformat()
    if isinstance(value, _uuid.UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(bytes(value))} bytes>"
    return str(value)


def _is_empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def compact(obj: Any) -> Any:
    """Drop None/empty values from mappings and make every value JSON-safe.

    List items are kept in place (a None cell in a table row is positional).
    Credential-looking keys are removed.
    """
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            name = str(key)
            if name.lower() in _SENSITIVE_KEYS:
                continue
            value = compact(value)
            if _is_empty(value):
                continue
            out[name] = value
        return out
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [compact(item) for item in obj]
    return _scalar(obj)


def tabular(rows: Iterable[Any], columns: Sequence[str] | None = None) -> dict:
    """Rows as ``{"columns": [...], "rows": [[...], ...]}``.

    Column names are sent once instead of on every row. Accepts dicts or
    sequences; for dicts the columns default to the keys in first-seen order.
    """
    rows = list(rows or [])
    if columns is None:
        seen: dict[str, None] = {}
        for row in rows:
            if isinstance(row, dict):
                for key in row:
                    seen.setdefault(str(key), None)
        columns = list(seen)
    columns = [str(column) for column in columns]
    out_rows = []
    for row in rows:
        if isinstance(row, dict):
            out_rows.append([_scalar(row.get(column)) for column in columns])
        else:
            out_rows.append([_scalar(cell) for cell in row])
    return {"columns": columns, "rows": out_rows}


def truncate_text(text: Any, max_chars: int = DEFAULT_TEXT_CHARS) -> str:
    """Keep the head and tail of a long text with a note on what was cut."""
    text = "" if text is None else str(text)
    max_chars = max(int(max_chars or 0), 40)
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    marker = f"\n...[{omitted} chars omitted]...\n"
    keep = max(max_chars - len(marker), 20)
    head = int(keep * 0.7)
    tail = keep - head
    return text[:head] + marker + (text[-tail:] if tail else "")


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "head", "noscript", "template"}
    _BREAK = {
        "br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
        "table", "ul", "ol", "section", "article", "blockquote", "pre", "hr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skipping += 1
        elif tag in self._BREAK:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skipping:
            self._skipping -= 1
        elif tag in self._BREAK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skipping:
            self.parts.append(data)


def html_to_text(html: Any) -> str:
    """Plain text from an HTML body: no tags, scripts, styles or entities."""
    if not html:
        return ""
    parser = _TextExtractor()
    try:
        parser.feed(str(html))
        parser.close()
    except Exception:  # noqa: BLE001 - malformed HTML still yields its text
        pass
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _size(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str))


def _lists(obj: Any, path: tuple = (), depth: int = 0) -> list[tuple[tuple, list]]:
    """(path, list) for every list worth shrinking, up to three levels deep."""
    found: list[tuple[tuple, list]] = []
    if depth > 3:
        return found
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "columns":
                continue
            if isinstance(value, list) and len(value) > 1:
                found.append((path + (key,), value))
            if isinstance(value, (dict, list)):
                found.extend(_lists(value, path + (key,), depth + 1))
    return found


def _get(obj: Any, path: tuple) -> Any:
    for key in path:
        obj = obj[key]
    return obj


def _set(obj: Any, path: tuple, value: Any) -> None:
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value


def _shrink_strings(obj: Any, cap: int, cut: list[int]) -> Any:
    if isinstance(obj, str):
        if len(obj) > cap:
            cut[0] += len(obj) - cap
            return truncate_text(obj, cap)
        return obj
    if isinstance(obj, dict):
        return {key: _shrink_strings(value, cap, cut) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_shrink_strings(item, cap, cut) for item in obj]
    return obj


def fit_result(envelope: Any, max_chars: int = DEFAULT_MAX_CHARS) -> Any:
    """Return ``envelope`` compacted and, if needed, shrunk to ``max_chars``.

    Nested None/empty values are dropped (top-level keys with an empty list
    or dict are kept). Shrinks the largest lists first (keeping their leading items), then long
    strings. When anything is dropped the result carries ``truncated: true``,
    ``omitted`` (items and/or chars) and a ``hint`` telling the model how to
    narrow the request or page instead.
    """
    if isinstance(envelope, dict):
        # Top-level empties stay: `"rows": []` is how "nothing found" reads.
        result = {
            str(key): compact(value)
            for key, value in envelope.items()
            if value is not None
            and value != ""
            and str(key).lower() not in _SENSITIVE_KEYS
        }
    else:
        result = {"status": "success", "result": compact(envelope)}
    max_chars = max(int(max_chars or DEFAULT_MAX_CHARS), 1000)
    if _size(result) <= max_chars:
        return result

    budget = max_chars - _NOTE_RESERVE
    omitted_items = 0
    kept_note = []

    candidates = sorted(_lists(result), key=lambda item: _size(item[1]), reverse=True)
    for path, original in candidates:
        if _size(result) <= budget:
            break
        low, high = 0, len(original)
        # Largest prefix of this list that brings the whole result in budget.
        while low < high:
            middle = (low + high + 1) // 2
            _set(result, path, original[:middle])
            if _size(result) <= budget:
                low = middle
            else:
                high = middle - 1
        _set(result, path, original[:low])
        if low < len(original):
            omitted_items += len(original) - low
            kept_note.append(f"{'.'.join(map(str, path))}: first {low} of {len(original)}")

    omitted_chars = 0
    cap = 4000
    while _size(result) > budget and cap >= 100:
        cut = [0]
        result = _shrink_strings(result, cap, cut)
        omitted_chars += cut[0]
        cap //= 2

    if _size(result) > budget:
        serialized = json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)
        omitted_chars += max(len(serialized) - budget, 0)
        result = {
            "status": result.get("status", "success"),
            "preview": truncate_text(serialized, budget - 100),
        }

    omitted: dict[str, int] = {}
    if omitted_items:
        omitted["items"] = omitted_items
    if omitted_chars:
        omitted["chars"] = omitted_chars
    shown = f" Shown: {'; '.join(kept_note)}." if kept_note else ""
    result["truncated"] = True
    result["omitted"] = omitted
    result["hint"] = (
        f"Result exceeded {max_chars} chars and was cut.{shown} Narrow the "
        "request (filters, fewer columns, a smaller limit) or page with "
        "cursor/offset; use response_format='concise' where offered."
    )
    return result
