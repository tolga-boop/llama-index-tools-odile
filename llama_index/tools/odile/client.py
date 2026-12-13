"""HTTP client for Odile Direct."""

import json
import math
import re
from http.client import HTTPException
from io import BytesIO
from itertools import count
from time import monotonic
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_BYTES = 8 * 1024 * 1024
_CAUTION = "Check the action status before retrying."
_UNMATCHED = object()


class OdileError(Exception):
    def __init__(self, code, message):
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


class _InvalidReceipt(OdileError, ValueError):
    """Malformed successful responses used to raise ValueError from json.loads."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Do not forward credentials or replay an action, even as a GET.
        return None


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Ambiguous JSON object")
    return fields


def _invalid_constant(_value):
    raise ValueError("Non-JSON number")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Number outside the supported range")
    return value


def _parse(data):
    try:
        text = data if isinstance(data, str) else data.decode("utf-8-sig")
        return json.loads(text, object_pairs_hook=_unique_fields,
                          parse_constant=_invalid_constant, parse_float=_finite_float)
    except (ValueError, RecursionError):
        return _UNMATCHED


def _text_documents(text, parts):
    """Locate complete JSON documents at block boundaries, ignoring prose."""
    syntax = json.JSONDecoder(parse_int=str, parse_float=str, parse_constant=str)
    offset = 0
    for index, part in enumerate(parts):
        end = offset + len(part)
        offset = end + 1
        candidate = part.removeprefix("\ufeff").lstrip(" \t\r\n")
        if not candidate:
            continue
        try:
            syntax.decode(candidate)
        except json.JSONDecodeError as error:
            # Only an unfinished document can continue into the next block.
            if error.pos != len(candidate) or index + 1 == len(parts):
                continue
        else:
            yield candidate
            continue

        start = end - len(candidate)
        try:
            _, stop = syntax.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        while stop > end:
            index += 1
            end += 1 + len(parts[index])
        if not text[stop:end].strip(" \t\r\n"):
            yield text[start:stop]


def _text_value(parts):
    text = "\n".join(parts)
    parsed = _parse(text.removeprefix("\ufeff"))
    if parsed is not _UNMATCHED:
        return parsed
    # Prose can surround a receipt spanning several blocks. Never trust the
    # permissive decoder's values, even if the whole reply looks like text.
    try:
        for document in _text_documents(text, parts):
            if _parse(document) is _UNMATCHED:
                break
        else:
            return text
    except RecursionError:
        pass
    raise _InvalidReceipt(-32603, f"Invalid JSON in MCP text. {_CAUTION}")


def _reply(body, rpc_id, failure):
    frames = body if isinstance(body, list) else [body]
    if len(frames) > 1:
        matches = sum(1 for f in frames if isinstance(f, dict) and f.get("jsonrpc") == "2.0"
                      and "method" not in f and type(f.get("id")) is int and f["id"] == rpc_id)
        if matches > 1:
            raise _InvalidReceipt(failure or -32603, f"Ambiguous JSON-RPC batch. {_CAUTION}")
    for frame in frames:
        if not isinstance(frame, dict) or frame.get("jsonrpc") != "2.0" or "method" in frame:
            continue
        # JSON true compares equal to 1 in Python. A gateway can return a
        # null id only as a diagnostic when it rejects the entire request.
        ident = frame.get("id", _UNMATCHED)
        matches = type(ident) is int and ident == rpc_id
        if not matches and not (failure and ident is None):
            continue
        if "error" in frame:
            error = frame["error"]
            if ("result" not in frame and isinstance(error, dict)
                    and type(error.get("code")) is int and isinstance(error.get("message"), str)):
                raise OdileError(failure or error["code"], error["message"])
            continue
        result = frame.get("result")
        if failure or not isinstance(result, dict):
            continue
        if "structuredContent" in result:
            return result["structuredContent"]
        if not isinstance(result.get("content"), list):
            continue
        parts = []
        for part in result["content"]:
            if not isinstance(part, dict) or not isinstance(part.get("type"), str):
                raise OdileError(-32603, f"Invalid MCP content. {_CAUTION}")
            if part["type"] == "text":
                if not isinstance(part.get("text"), str):
                    raise OdileError(-32603, f"Invalid MCP text. {_CAUTION}")
                parts.append(part["text"])
        return _text_value(parts)
    return _UNMATCHED


def _chunks(stream, failure, deadline):
    remaining = MAX_BYTES
    while True:
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError
        # read(n) can wait for all n bytes on an otherwise idle live stream.
        chunk = stream.read1(min(65536, remaining + 1))
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError
        if not chunk:
            if getattr(stream, "length", 0):
                raise HTTPException("Incomplete response")
            return
        yield chunk[:remaining]
        remaining -= len(chunk)
        if remaining < 0:
            raise OdileError(failure or -32603, f"MCP response exceeded byte limit. {_CAUTION}")


def _lines(chunks):
    """Split SSE on CR, LF or CRLF, including a CRLF split across reads."""
    line = bytearray()
    skip_lf = False
    first = True
    for chunk in chunks:
        if skip_lf and chunk.startswith(b"\n"):
            chunk = chunk[1:]
        start = 0
        skip_lf = chunk.endswith(b"\r")
        for end in re.finditer(rb"\r\n?|\n", chunk):
            line.extend(chunk[start:end.start()])
            yield line.removeprefix(b"\xef\xbb\xbf") if first else line
            first = False
            line = bytearray()
            start = end.end()
        line.extend(chunk[start:])
    if line:
        yield line.removeprefix(b"\xef\xbb\xbf") if first else line


def _events(chunks):
    data = bytearray()
    for line in _lines(chunks):
        if not line:
            if data:
                yield _parse(data)
                data.clear()
        elif line == b"data" or line.startswith(b"data:"):
            data.extend(line[5:].removeprefix(b" "))
            data.append(10)
    # Only a clean EOF can finish an unterminated final event.
    if data:
        yield _parse(data)


def _read_reply(stream, status, media_type, rpc_id, deadline):
    failure = status if not 200 <= status < 300 else None
    if 300 <= status < 400:
        raise OdileError(status, f"Refused HTTP redirect. {_CAUTION}")
    chunks = _chunks(stream, failure, deadline)
    try:
        if media_type == "text/event-stream":
            for frame in _events(chunks):
                value = _reply(frame, rpc_id, failure)
                if value is not _UNMATCHED:
                    return value
        else:
            raw = b"".join(chunks)
            body = _parse(raw)
            value = _reply(body, rpc_id, failure)
            if value is not _UNMATCHED:
                return value
            if failure and isinstance(body, dict) and "id" not in body and "jsonrpc" not in body:
                error = body.get("error")
                detail = error.get("message") if isinstance(error, dict) else error
                for message in (detail, body.get("message")):
                    if isinstance(message, str) and message.strip():
                        raise OdileError(status, message)
            if failure and body is _UNMATCHED and media_type in ("", "text/plain") and raw.strip():
                raise OdileError(status, raw[:512].decode("utf-8", errors="replace").strip())
    except (OSError, HTTPException) as error:
        raise OdileError(failure or -32603, f"MCP response interrupted. {_CAUTION}") from error
    if failure:
        raise OdileError(status, f"HTTP {status}. {_CAUTION}")
    raise _InvalidReceipt(-32603, f"No matching JSON-RPC reply. {_CAUTION}")


def _validate_call(arguments):
    """Check the real-call boundaries even when the caller bypasses tool schemas."""
    if arguments.get("on_behalf_consent") is not True:
        raise OdileError(-32602, "Explicit consent is required to call a business.")
    purpose = arguments.get("purpose", "information")
    if not isinstance(purpose, str) or purpose not in ("information", "message"):
        raise OdileError(-32602, "Use information or message for purpose.")
    if purpose == "message" and "questions" in arguments:
        raise OdileError(-32602, "A message call cannot include questions.")
    if "max_seconds" in arguments:
        seconds = arguments["max_seconds"]
        if type(seconds) is not int or not 60 <= seconds <= 600:
            raise OdileError(-32602, "max_seconds must be an integer from 60 to 600.")
    if "questions" in arguments:
        questions = arguments["questions"]
        if (not isinstance(questions, list) or len(questions) > 5
                or any(not isinstance(q, str) or not 1 <= len(q) <= 200 for q in questions)):
            raise OdileError(-32602, "Use up to five questions of 1 to 200 characters each.")
    key = arguments.get("message_id")
    if not isinstance(key, str) or not key.strip() or len(key) > 160:
        raise OdileError(-32602, "Provide a stable message_id of 1 to 160 characters.")


def _validate_send(arguments):
    """A handoff id belongs to one booking. Never let it ride on another skill."""
    if "request_id" in arguments:
        request_id = arguments["request_id"]
        if (arguments.get("skill") != "book" or not isinstance(request_id, str)
                or not request_id.strip() or len(request_id) > 160):
            raise OdileError(-32602, "Use a request_id of 1 to 160 characters only with book.")


class OdileDirectClient:
    def __init__(self, base_url="https://odilelabs.com/mcp/direct", api_key=None, timeout=30, fetch=None):
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.fetch = fetch
        self._ids = count(1)

    def _fetch(self, request, rpc_id):
        deadline = None if self.timeout is None else monotonic() + self.timeout
        if self.fetch is not None:
            # The optional fetch adapter returns a buffered (status, bytes) pair.
            status, body = self.fetch(request)
            if isinstance(body, str):
                body = body.encode("utf-8")
            # Only the built-in transport has Content-Type. Look for a data
            # line inside the same byte budget, ignoring other SSE fields.
            sse = re.search(rb"(?:^(?:\xef\xbb\xbf)?|[\r\n])data:", body[:MAX_BYTES])
            return _read_reply(BytesIO(body), status, "text/event-stream" if sse else "", rpc_id, deadline)
        try:
            response = build_opener(_NoRedirect).open(request, timeout=self.timeout)
        except HTTPError as error:
            response = error
        except (OSError, HTTPException) as error:
            raise OdileError(-32603, f"MCP request interrupted. {_CAUTION}") from error
        with response:
            media_type = (response.headers or {}).get("Content-Type", "").partition(";")[0].strip().lower()
            return _read_reply(response, response.status, media_type, rpc_id, deadline)

    def call(self, tool, arguments):
        if tool == "call_business":
            _validate_call(arguments)
        if tool == "send_to_business":
            _validate_send(arguments)
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        rpc_id = next(self._ids)
        request = Request(self.base_url, data=json.dumps({
            "jsonrpc": "2.0", "id": rpc_id, "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        }).encode(), headers=headers, method="POST")
        return self._fetch(request, rpc_id)
