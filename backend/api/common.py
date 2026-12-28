from __future__ import annotations

import base64
import binascii
import hmac
import json
import os
from typing import Any, Mapping

TRUE_VALUES = {"1", "true", "yes", "on"}
FALSE_VALUES = {"0", "false", "no", "off"}


def env_flag(name: str, *, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean value (1/0, true/false).")


def allowed_origin() -> str:
    return os.environ.get("ALLOWED_ORIGIN", "http://localhost:5173").strip()


def response(
    status: int,
    payload: Mapping[str, Any],
    *,
    extra_headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Access-Control-Allow-Origin": allowed_origin(),
        "Access-Control-Allow-Headers": "Content-Type,X-Demo-Passcode",
        "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
        "Cache-Control": "no-store",
        "Vary": "Origin",
    }
    if extra_headers:
        headers.update(extra_headers)
    return {
        "statusCode": status,
        "headers": headers,
        "body": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
    }


def error(
    status: int,
    message: str,
    *,
    code: str | None = None,
    extra_headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"error": message}
    if code:
        payload["code"] = code
    return response(status, payload, extra_headers=extra_headers)


def header(event: Mapping[str, Any], name: str) -> str:
    headers = event.get("headers")
    if not isinstance(headers, Mapping):
        return ""
    wanted = name.lower()
    for key, value in headers.items():
        if str(key).lower() == wanted:
            return str(value)
    return ""


def passcode_matches(event: Mapping[str, Any]) -> bool:
    expected = os.environ.get("DEMO_PASSCODE", "")
    provided = header(event, "X-Demo-Passcode")
    if not expected or not provided:
        return False
    return hmac.compare_digest(
        expected.encode("utf-8"),
        provided.encode("utf-8"),
    )


def require_passcode(event: Mapping[str, Any]) -> dict[str, Any] | None:
    if passcode_matches(event):
        return None
    return error(401, "Missing or invalid demo passcode.", code="unauthorized")


def json_body(event: Mapping[str, Any], *, max_chars: int = 16_384) -> dict[str, Any]:
    body = event.get("body", "")
    if not isinstance(body, str):
        raise ValueError("Request body must be a JSON object.")
    if event.get("isBase64Encoded") is True:
        try:
            body = base64.b64decode(body, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError) as exc:
            raise ValueError("Request body is not valid base64 JSON.") from exc
    if len(body) > max_chars:
        raise ValueError("Request body is too large.")
    if not body.strip():
        raise ValueError("Request body is required.")
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError("Request body is not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")
    return payload


def request_method(event: Mapping[str, Any]) -> str:
    context = event.get("requestContext")
    if isinstance(context, Mapping):
        http = context.get("http")
        if isinstance(http, Mapping):
            return str(http.get("method", "")).upper()
    return ""


def positive_int_env(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value