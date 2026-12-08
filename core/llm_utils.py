"""Shared LLM helpers: structured output with token accounting."""

from __future__ import annotations
import json
import re
from typing import Any, Optional, Type, TypeVar
from pydantic import BaseModel
from config.settings import get_llm, settings
from core.budget import get_budget

T = TypeVar("T", bound=BaseModel)


def _extract_json(text: str) -> Optional[Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}|\[[\s\S]*\]", text)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
    return None


def _record_usage(resp: Any, model: str) -> None:
    budget = get_budget()
    meta = getattr(resp, "response_metadata", None) or {}
    usage = meta.get("token_usage") or meta.get("usage") or {}
    if not usage and hasattr(resp, "usage_metadata"):
        um = resp.usage_metadata or {}
        usage = {
            "prompt_tokens": um.get("input_tokens") or um.get("prompt_tokens") or 0,
            "completion_tokens": um.get("output_tokens") or um.get("completion_tokens") or 0,
        }
    inp = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    out = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    if inp or out:
        budget.record(model, inp, out)
    else:
        budget.record(model, 400, 200)


def structured_invoke(
    role: str,
    schema: Type[T],
    system: str,
    user: str,
    fallback: Optional[T] = None,
) -> T:
    llm = get_llm(role)
    model_name = getattr(settings, f"{role}_model", None) or settings.writer_model

    try:
        structured = llm.with_structured_output(schema)
        result = structured.invoke([
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ])
        # Best-effort usage (structured path may not expose raw response)
        get_budget().record(model_name, 500, 300)
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):
            return schema.model_validate(result)
    except Exception:
        pass

    try:
        prompt = (
            f"{system}\n\nRespond with valid JSON matching this schema:\n"
            f"{schema.model_json_schema()}\n\nUser:\n{user}"
        )
        resp = llm.invoke(prompt)
        _record_usage(resp, model_name)
        content = getattr(resp, "content", None) or str(resp)
        data = _extract_json(content)
        if data is not None:
            return schema.model_validate(data)
    except Exception:
        pass

    if fallback is not None:
        return fallback
    raise RuntimeError(f"structured_invoke failed for role={role}, schema={schema.__name__}")
