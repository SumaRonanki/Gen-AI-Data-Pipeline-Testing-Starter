"""Minimal local Ollama client for model discovery and JSON rule generation."""
from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MAX_MODEL_CHECKS = 24
MODEL_NUM_PREDICT = 2048
MODEL_NUM_CTX = 4096


class OllamaError(RuntimeError):
    """Ollama is unavailable or returned an invalid response."""


def _rule_schema(op: str, arguments: dict) -> dict:
    properties = {"id": {"type": "string"}, "op": {"type": "string", "const": op}, "rationale": {"type": "string"}, **arguments}
    required = ["id", "op", "rationale"]
    required.extend(k for k, v in arguments.items() if v.pop("_required", False))
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def build_rule_schema(columns: list[str], allowed_ops: set[str] | None = None, min_checks: int = 1) -> dict:
    column = {"type": "string", "enum": columns}
    variants = [
                _rule_schema("not_null", {"column": {**column, "_required": True}}),
                _rule_schema("type", {"column": {**column, "_required": True}, "dtype": {"type": "string", "enum": ["numeric", "string", "datetime", "boolean"], "_required": True}, "allow_missing": {"type": "boolean", "_required": True}}),
                _rule_schema("allowed_values", {"column": {**column, "_required": True}, "values": {"type": "array", "minItems": 1, "maxItems": 200, "items": {"type": ["string", "number", "boolean", "null"]}, "_required": True}}),
                _rule_schema("range", {"column": {**column, "_required": True}, "min": {"type": "number"}, "max": {"type": "number"}}),
                _rule_schema("unique", {"column": {**column, "_required": True}}),
                _rule_schema("max_null_fraction", {"column": {**column, "_required": True}, "max_fraction": {"type": "number", "minimum": 0, "maximum": 1, "_required": True}}),
                _rule_schema("compare_columns", {"left": {**column, "_required": True}, "operator": {"type": "string", "enum": ["gt", "ge", "lt", "le", "eq"], "_required": True}, "right": {**column, "_required": True}}),
    ]
    ops = ["not_null", "type", "allowed_values", "range", "unique", "max_null_fraction", "compare_columns"]
    items = [variant for op, variant in zip(ops, variants) if allowed_ops is None or op in allowed_ops]
    return {
    "type": "object",
    "properties": {
        "version": {"type": "integer", "enum": [1]},
        "checks": {
            "type": "array",
            "minItems": max(1, min(min_checks, MAX_MODEL_CHECKS)),
            "maxItems": MAX_MODEL_CHECKS,
            "items": {"oneOf": items},
        },
    },
    "required": ["version", "checks"],
    "additionalProperties": False,
    }


def _url(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + path


def list_models(base_url: str = "http://localhost:11434", timeout: float = 4.0) -> list[str]:
    request = Request(_url(base_url, "/api/tags"), headers={"Accept": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (URLError, HTTPError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise OllamaError(f"Could not reach Ollama at {base_url}: {exc}") from exc
    return sorted(model["name"] for model in body.get("models", []) if isinstance(model, dict) and isinstance(model.get("name"), str))


def generate_rule_json(model: str, prompt: str, base_url: str = "http://localhost:11434", timeout: float = 480.0, columns: list[str] | None = None, allowed_ops: set[str] | None = None, min_checks: int = 1) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False, "format": build_rule_schema(columns, allowed_ops, min_checks) if columns else {"type": "object"}, "options": {"temperature": 0.1, "num_predict": MODEL_NUM_PREDICT, "num_ctx": MODEL_NUM_CTX}}
    request = Request(_url(base_url, "/api/generate"), data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json", "Accept": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (URLError, HTTPError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise OllamaError(f"Ollama generation failed: {exc}") from exc
    text = body.get("response")
    if not isinstance(text, str) or not text.strip():
        raise OllamaError("Ollama returned an empty response")
    return text.strip()
