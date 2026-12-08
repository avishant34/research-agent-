"""
Central configuration — all secrets & production knobs via environment variables.
No pydantic-settings dependency (works offline).
"""

import os
from typing import List, Optional


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def _env_bool(key: str, default: bool = False) -> bool:
    return _env(key, str(default)).lower() in ("1", "true", "yes", "on")


def _env_float(key: str, default: float) -> float:
    try:
        return float(_env(key, str(default)))
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(_env(key, str(default)))
    except ValueError:
        return default


def _env_list(key: str, default: List[str]) -> List[str]:
    raw = _env(key, "")
    if not raw:
        return default
    return [x.strip() for x in raw.split(",") if x.strip()]


class Settings:
    openai_api_key: Optional[str] = _env("OPENAI_API_KEY") or None
    anthropic_api_key: Optional[str] = _env("ANTHROPIC_API_KEY") or None
    llm_provider: str = _env("LLM_PROVIDER", "mock")
    planner_model: str = _env("PLANNER_MODEL", "gpt-4o-mini")
    researcher_model: str = _env("RESEARCHER_MODEL", "gpt-4o-mini")
    critic_model: str = _env("CRITIC_MODEL", "gpt-4o")
    writer_model: str = _env("WRITER_MODEL", "gpt-4o")
    temperature: float = _env_float("LLM_TEMPERATURE", 0.0)

    tavily_api_key: Optional[str] = _env("TAVILY_API_KEY") or None
    pinecone_api_key: Optional[str] = _env("PINECONE_API_KEY") or None
    pinecone_index: str = _env("PINECONE_INDEX", "research-agent")
    weaviate_url: Optional[str] = _env("WEAVIATE_URL") or None
    embedding_model: str = _env("EMBEDDING_MODEL", "text-embedding-3-small")
    use_bm25: bool = _env_bool("USE_BM25", True)
    hybrid_alpha: float = _env_float("HYBRID_ALPHA", 0.6)

    private_kb_priority: bool = _env_bool("PRIVATE_KB_PRIORITY", True)
    private_kb_boost: float = _env_float("PRIVATE_KB_BOOST", 0.25)

    domain_whitelist: List[str] = _env_list("DOMAIN_WHITELIST", [
        "docs.langchain.com", "github.com", "arxiv.org", "openai.com",
        "anthropic.com", "huggingface.co", "microsoft.com", "google.com",
        "aws.amazon.com", "cloud.google.com", "frenxt.com", "activewizards.com",
        "jxxy.net", "example.com",
    ])
    domain_blacklist: List[str] = _env_list("DOMAIN_BLACKLIST", ["pinterest.com", "quora.com"])

    postgres_uri: Optional[str] = _env("POSTGRES_URI") or None
    redis_url: Optional[str] = _env("REDIS_URL") or None
    use_memory_checkpointer: bool = _env_bool("USE_MEMORY_CHECKPOINTER", True)

    langsmith_api_key: Optional[str] = _env("LANGCHAIN_API_KEY") or None
    langsmith_project: str = _env("LANGCHAIN_PROJECT", "production-research-agent")
    langsmith_tracing: bool = _env_bool("LANGCHAIN_TRACING_V2", False)

    max_tokens_per_run: int = _env_int("MAX_TOKENS_PER_RUN", 12000)
    max_cost_usd_per_run: float = _env_float("MAX_COST_USD_PER_RUN", 0.50)
    max_retrieval_attempts: int = _env_int("MAX_RETRIEVAL_ATTEMPTS", 3)
    max_concurrency: int = _env_int("MAX_CONCURRENCY", 4)
    recursion_limit: int = _env_int("RECURSION_LIMIT", 30)

    enable_hitl: bool = _env_bool("ENABLE_HITL", False)
    hitl_interrupt_before: List[str] = ["writer"]

    enable_ragas: bool = _env_bool("ENABLE_RAGAS", False)
    faithfulness_threshold: float = _env_float("FAITHFULNESS_THRESHOLD", 0.75)
    citation_accuracy_threshold: float = _env_float("CITATION_ACCURACY_THRESHOLD", 0.80)


settings = Settings()


def get_llm(role: str = "writer"):
    provider = settings.llm_provider.lower()
    if provider == "mock" or (not settings.openai_api_key and not settings.anthropic_api_key):
        class MockLLM:
            def invoke(self, *args, **kwargs):
                return type("R", (), {"content": "{}"})()
            def with_structured_output(self, schema):
                return self
        return MockLLM()

    model_map = {
        "planner": settings.planner_model,
        "researcher": settings.researcher_model,
        "critic": settings.critic_model,
        "writer": settings.writer_model,
        "grader": settings.planner_model,
    }
    model_name = model_map.get(role, settings.writer_model)

    if provider == "anthropic" and settings.anthropic_api_key:
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=model_name if "claude" in model_name else "claude-3-5-sonnet-20241022",
            temperature=settings.temperature,
            api_key=settings.anthropic_api_key,
            max_tokens=4096,
        )

    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=model_name,
        temperature=settings.temperature,
        api_key=settings.openai_api_key,
        max_tokens=4096,
    )
