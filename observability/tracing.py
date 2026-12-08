"""
LangSmith tracing + local structured logs.
"""

import os
from config.settings import settings


def enable_langsmith():
    """
    Call once at process start.
    Requires LANGCHAIN_API_KEY and optionally LANGCHAIN_PROJECT.
    """
    if settings.langsmith_api_key:
        os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
        os.environ["LANGCHAIN_TRACING_V2"] = "true" if settings.langsmith_tracing else "false"
        os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
        print(f"[observability] LangSmith enabled → project={settings.langsmith_project}")
    else:
        print("[observability] LangSmith disabled (no LANGCHAIN_API_KEY)")


def log_node(node_name: str, payload: dict) -> dict:
    """Attach structured observability payload that ends up in state['traces']."""
    return {
        "node": node_name,
        "ts": __import__("datetime").datetime.utcnow().isoformat(),
        **payload,
    }
