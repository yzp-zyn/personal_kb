"""集中读取配置，避免在业务代码里到处散落 os.getenv。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from .errors import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是整数，当前值为 {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是数字，当前值为 {raw!r}") from exc


def _first_env(*names: str) -> str:
    for name in names:
        value = os.getenv(name)
        if value is not None and value.strip():
            return value.strip()
    return ""


def _resolve_data_dir() -> Path:
    raw = os.getenv("PKB_DATA_DIR", "data").strip() or "data"
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def normalize_provider(provider: str, *, kind: str) -> str:
    """把 provider 名称规范化成 zhipu / openai_compatible。"""
    value = (provider or "").strip().lower()
    if value in {"zhipu", "zhipuai"}:
        return "zhipu"
    if value in {"openai_compatible", "openai-compatible", "openai"}:
        return "openai_compatible"
    raise ConfigError(
        f"{kind} provider 只支持 zhipu 或 openai_compatible，当前为 {provider!r}"
    )


@dataclass(frozen=True)
class Settings:
    org: str = "datawhalechina"
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")

    github_token: str | None = None

    llm_provider: str = "zhipu"
    llm_model: str = "glm-4-flash"
    llm_api_key: str = ""
    llm_base_url: str | None = None
    llm_temperature: float = 0.2
    llm_max_tokens: int = 1024
    llm_timeout: float = 60.0
    llm_max_retries: int = 3

    summary_max_chars: int = 12000
    summary_max_tokens: int = 700
    summary_delay_seconds: float = 1.0

    embedding_provider: str = "zhipu"
    embedding_model: str = "embedding-3"
    embedding_api_key: str = ""
    embedding_base_url: str | None = None
    embedding_batch_size: int = 16
    embedding_timeout: float = 60.0
    embedding_max_retries: int = 3

    chunk_size: int = 500
    chunk_overlap: int = 100
    retrieval_k: int = 4
    collection_name: str = "personal_kb"
    max_history_messages: int = 6

    remove_urls: bool = True
    filter_boilerplate: bool = True
    log_level: str = "INFO"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def knowledge_dir(self) -> Path:
        return self.data_dir / "knowledge"

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / "vector" / "chroma"

    @property
    def meta_dir(self) -> Path:
        return self.data_dir / "meta"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    def org_raw_dir(self, org: str | None = None) -> Path:
        return self.raw_dir / (org or self.org)

    def org_meta_dir(self, org: str | None = None) -> Path:
        return self.meta_dir / (org or self.org)

    def summary_dir(self, org: str | None = None) -> Path:
        return self.knowledge_dir / "readme_summary" / (org or self.org)


def load_settings(
    env_file: str | Path | None = None,
    *,
    log_level: str | None = None,
) -> Settings:
    """读取 .env 与进程环境变量，构造 Settings。

    已有进程环境变量优先于 .env（load_dotenv 默认不覆盖）。如果显式传入
    env_file，只用该文件；否则加载项目根目录下的 .env。
    """
    if env_file:
        load_dotenv(Path(env_file).expanduser(), override=False)
    else:
        load_dotenv(PROJECT_ROOT / ".env", override=False)

    llm_provider = normalize_provider(
        os.getenv("LLM_PROVIDER", "zhipu"), kind="LLM"
    )
    embedding_provider_raw = os.getenv("EMBEDDING_PROVIDER") or llm_provider
    embedding_provider = normalize_provider(
        embedding_provider_raw, kind="Embedding"
    )

    llm_model = (
        _first_env("LLM_MODEL")
        or ("glm-4-flash" if llm_provider == "zhipu" else "")
    )
    embedding_model = (
        _first_env("EMBEDDING_MODEL")
        or ("embedding-3" if embedding_provider == "zhipu" else "")
    )

    zhipu_key = _first_env("ZHIPUAI_API_KEY", "ZHIPU_API_KEY")
    openai_key = _first_env("OPENAI_API_KEY")

    llm_api_key = _first_env("LLM_API_KEY")
    if not llm_api_key:
        llm_api_key = zhipu_key if llm_provider == "zhipu" else openai_key

    embedding_api_key = _first_env("EMBEDDING_API_KEY")
    if not embedding_api_key:
        embedding_api_key = (
            zhipu_key if embedding_provider == "zhipu" else openai_key
        )
    if not embedding_api_key and embedding_provider == llm_provider:
        embedding_api_key = llm_api_key

    embedding_base_url = _first_env("EMBEDDING_BASE_URL")
    if not embedding_base_url and embedding_provider == llm_provider:
        embedding_base_url = _first_env("LLM_BASE_URL")

    chunk_size = _env_int("CHUNK_SIZE", 500)
    chunk_overlap = _env_int("CHUNK_OVERLAP", 100)
    if chunk_size <= 0:
        raise ConfigError("CHUNK_SIZE 必须大于 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ConfigError("CHUNK_OVERLAP 必须大于等于 0 且小于 CHUNK_SIZE")

    retrieval_k = _env_int("RETRIEVAL_K", 4)
    if retrieval_k <= 0:
        raise ConfigError("RETRIEVAL_K 必须大于 0")

    batch_size = _env_int("EMBEDDING_BATCH_SIZE", 16)
    if batch_size <= 0:
        raise ConfigError("EMBEDDING_BATCH_SIZE 必须大于 0")

    settings = Settings(
        org=_first_env("GITHUB_ORG") or "datawhalechina",
        data_dir=_resolve_data_dir(),
        github_token=_first_env("GITHUB_TOKEN", "TOKEN") or None,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        llm_base_url=_first_env("LLM_BASE_URL") or None,
        llm_temperature=_env_float("LLM_TEMPERATURE", 0.2),
        llm_max_tokens=_env_int("LLM_MAX_TOKENS", 1024),
        llm_timeout=_env_float("LLM_TIMEOUT", 60.0),
        llm_max_retries=_env_int("LLM_MAX_RETRIES", 3),
        summary_max_chars=_env_int("SUMMARY_MAX_CHARS", 12000),
        summary_max_tokens=_env_int("SUMMARY_MAX_TOKENS", 700),
        summary_delay_seconds=_env_float("SUMMARY_DELAY_SECONDS", 1.0),
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        embedding_api_key=embedding_api_key,
        embedding_base_url=embedding_base_url or None,
        embedding_batch_size=batch_size,
        embedding_timeout=_env_float("EMBEDDING_TIMEOUT", 60.0),
        embedding_max_retries=_env_int("EMBEDDING_MAX_RETRIES", 3),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        retrieval_k=retrieval_k,
        collection_name=_first_env("COLLECTION_NAME") or "personal_kb",
        max_history_messages=_env_int("MAX_HISTORY_MESSAGES", 6),
        remove_urls=_env_bool("REMOVE_URLS", True),
        filter_boilerplate=_env_bool("FILTER_BOILERPLATE", True),
        log_level=(log_level or _first_env("PKB_LOG_LEVEL") or "INFO").upper(),
    )
    return settings
