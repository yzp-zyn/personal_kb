"""LLM / Embedding 客户端。

设计目标：
- 用 .env 切换模型服务，业务代码不关心厂商差异；
- 智谱走官方 ``zhipuai`` SDK，其它服务走 OpenAI 兼容协议；
- 对限流、超时、5xx 做有限次指数退避重试；
- 统一返回纯文本 / 向量列表，方便测试与替换。

支持的 provider：
- ``zhipu``：智谱开放平台（默认 glm-4-flash / embedding-3）
- ``openai_compatible``：任何 OpenAI 兼容接口（DeepSeek、Moonshot、OpenAI 等）
"""

from __future__ import annotations

import logging
import time
from typing import Any, Protocol, Sequence

from .config import Settings, normalize_provider
from .errors import ConfigError, ProviderError

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class ChatClient(Protocol):
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str: ...


class EmbeddingClient(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def _extract_text_content(content: Any) -> str:
    """兼容字符串和 content block 列表两种响应形式。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
            else:
                text = getattr(item, "text", None) or getattr(item, "content", None)
            if text:
                parts.append(str(text))
        return "".join(parts).strip()
    return str(content).strip()


def _status_code(exc: Exception) -> int | None:
    for attr in ("status_code", "status", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    if response is not None:
        value = getattr(response, "status_code", None)
        if isinstance(value, int):
            return value
    return None


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if type(exc).__name__ in {
        "RateLimitError",
        "APIConnectionError",
        "APITimeoutError",
        "InternalServerError",
        "ServiceUnavailableError",
        "ConnectError",
        "ReadTimeout",
        "RemoteProtocolError",
    }:
        return True
    return _status_code(exc) in _RETRYABLE_STATUS


def _call_with_retries(fn, *, label: str, retries: int):
    attempts = max(1, retries)
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= attempts or not _is_retryable(exc):
                raise
            wait = min(2 ** (attempt - 1), 8)
            logger.warning(
                "%s 第 %d/%d 次调用失败：%s；%.1f 秒后重试",
                label,
                attempt,
                attempts,
                exc,
                wait,
            )
            time.sleep(wait)
    raise AssertionError("unreachable")


class ZhipuChatClient:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        max_retries: int = 3,
        base_url: str | None = None,
    ) -> None:
        if not api_key:
            raise ConfigError("缺少智谱 API Key，请在 .env 设置 ZHIPUAI_API_KEY 或 LLM_API_KEY")
        if not model:
            raise ConfigError("缺少 LLM_MODEL")
        try:
            from zhipuai import ZhipuAI
        except ImportError as exc:  # pragma: no cover - 依赖缺失时给出可执行提示
            raise ConfigError("未安装 zhipuai，请执行 pip install -r requirements.txt") from exc
        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": timeout,
            "max_retries": 0,  # 重试由本模块统一控制
        }
        if base_url:
            kwargs["base_url"] = base_url
        self._client = ZhipuAI(**kwargs)
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_retries = max_retries

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        payload = [
            {
                "role": str(message.get("role") or "user"),
                "content": str(message.get("content") or ""),
            }
            for message in messages
        ]

        def call():
            return self._client.chat.completions.create(
                model=self._model,
                messages=payload,
                temperature=self._temperature if temperature is None else temperature,
                max_tokens=self._max_tokens if max_tokens is None else max_tokens,
            )

        try:
            response = _call_with_retries(
                call, label="智谱 chat", retries=self._max_retries
            )
        except Exception as exc:
            raise ProviderError(f"智谱 chat 调用失败：{exc}") from exc
        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise ProviderError("智谱 chat 返回格式异常") from exc
        text = _extract_text_content(content)
        if not text:
            raise ProviderError("智谱 chat 返回了空内容")
        return text


class ZhipuEmbeddingClient:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        batch_size: int = 16,
        timeout: float = 60.0,
        max_retries: int = 3,
        base_url: str | None = None,
    ) -> None:
        if not api_key:
            raise ConfigError(
                "缺少智谱 API Key，请在 .env 设置 ZHIPUAI_API_KEY、EMBEDDING_API_KEY 或 LLM_API_KEY"
            )
        if not model:
            raise ConfigError("缺少 EMBEDDING_MODEL")
        try:
            from zhipuai import ZhipuAI
        except ImportError as exc:  # pragma: no cover
            raise ConfigError("未安装 zhipuai，请执行 pip install -r requirements.txt") from exc
        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": timeout,
            "max_retries": 0,
        }
        if base_url:
            kwargs["base_url"] = base_url
        self._client = ZhipuAI(**kwargs)
        self._model = model
        self._batch_size = max(1, batch_size)
        self._max_retries = max_retries

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        texts = [str(text) for text in texts]
        if not texts:
            return []
        result: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]

            def call(batch_texts=batch):
                return self._client.embeddings.create(
                    model=self._model, input=batch_texts
                )

            try:
                response = _call_with_retries(
                    call, label="智谱 embedding", retries=self._max_retries
                )
            except Exception as exc:
                raise ProviderError(f"智谱 embedding 调用失败：{exc}") from exc
            data = getattr(response, "data", None)
            if not data:
                raise ProviderError("智谱 embedding 返回了空数据")
            ordered = sorted(data, key=lambda item: getattr(item, "index", 0))
            if len(ordered) != len(batch):
                raise ProviderError(
                    f"智谱 embedding 返回数量不匹配：请求 {len(batch)}，返回 {len(ordered)}"
                )
            for item in ordered:
                embedding = getattr(item, "embedding", None)
                if embedding is None and isinstance(item, dict):
                    embedding = item.get("embedding")
                if embedding is None:
                    raise ProviderError("智谱 embedding 返回格式异常")
                result.append([float(value) for value in embedding])
        dimensions = {len(vector) for vector in result}
        if len(dimensions) > 1:
            raise ProviderError(f"embedding 维度不一致：{sorted(dimensions)}")
        return result


class OpenAICompatibleChatClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ConfigError(
                "缺少 API Key，请在 .env 设置 LLM_API_KEY（或对应厂商的 *_API_KEY）"
            )
        if not base_url:
            raise ConfigError(
                "LLM_PROVIDER=openai_compatible 时必须设置 LLM_BASE_URL，例如 https://api.deepseek.com"
            )
        if not model:
            raise ConfigError("缺少 LLM_MODEL")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ConfigError("未安装 openai，请执行 pip install openai") from exc
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,
        )
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_retries = max_retries

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        payload = [
            {
                "role": str(message.get("role") or "user"),
                "content": str(message.get("content") or ""),
            }
            for message in messages
        ]

        def call():
            return self._client.chat.completions.create(
                model=self._model,
                messages=payload,
                temperature=self._temperature if temperature is None else temperature,
                max_tokens=self._max_tokens if max_tokens is None else max_tokens,
            )

        try:
            response = _call_with_retries(
                call, label="LLM chat", retries=self._max_retries
            )
        except Exception as exc:
            raise ProviderError(f"LLM chat 调用失败：{exc}") from exc
        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise ProviderError("LLM chat 返回格式异常") from exc
        text = _extract_text_content(content)
        if not text:
            raise ProviderError("LLM chat 返回了空内容")
        return text


class OpenAICompatibleEmbeddingClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        batch_size: int = 16,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ConfigError(
                "缺少 Embedding API Key，请在 .env 设置 EMBEDDING_API_KEY 或 LLM_API_KEY"
            )
        if not base_url:
            raise ConfigError(
                "EMBEDDING_PROVIDER=openai_compatible 时必须设置 EMBEDDING_BASE_URL"
            )
        if not model:
            raise ConfigError("缺少 EMBEDDING_MODEL")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ConfigError("未安装 openai，请执行 pip install openai") from exc
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,
        )
        self._model = model
        self._batch_size = max(1, batch_size)
        self._max_retries = max_retries

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        texts = [str(text) for text in texts]
        if not texts:
            return []
        result: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]

            def call(batch_texts=batch):
                return self._client.embeddings.create(
                    model=self._model, input=batch_texts
                )

            try:
                response = _call_with_retries(
                    call, label="embedding", retries=self._max_retries
                )
            except Exception as exc:
                raise ProviderError(f"embedding 调用失败：{exc}") from exc
            data = getattr(response, "data", None)
            if not data:
                raise ProviderError("embedding 返回了空数据")
            ordered = sorted(data, key=lambda item: getattr(item, "index", 0))
            if len(ordered) != len(batch):
                raise ProviderError(
                    f"embedding 返回数量不匹配：请求 {len(batch)}，返回 {len(ordered)}"
                )
            for item in ordered:
                embedding = getattr(item, "embedding", None)
                if embedding is None and isinstance(item, dict):
                    embedding = item.get("embedding")
                if embedding is None:
                    raise ProviderError("embedding 返回格式异常")
                result.append([float(value) for value in embedding])
        dimensions = {len(vector) for vector in result}
        if len(dimensions) > 1:
            raise ProviderError(f"embedding 维度不一致：{sorted(dimensions)}")
        return result


def build_chat_client(settings: Settings) -> ChatClient:
    provider = normalize_provider(settings.llm_provider, kind="LLM")
    if not settings.llm_model:
        raise ConfigError("缺少 LLM_MODEL，请在 .env 中设置")
    if not settings.llm_api_key:
        raise ConfigError(
            "缺少 LLM API Key，请在 .env 设置 LLM_API_KEY；智谱也可设置 ZHIPUAI_API_KEY"
        )
    if provider == "zhipu":
        return ZhipuChatClient(
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout,
            max_retries=settings.llm_max_retries,
            base_url=settings.llm_base_url,
        )
    if not settings.llm_base_url:
        raise ConfigError(
            "LLM_PROVIDER=openai_compatible 时必须设置 LLM_BASE_URL，"
            "例如 https://api.deepseek.com"
        )
    return OpenAICompatibleChatClient(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout,
        max_retries=settings.llm_max_retries,
    )


def build_embedding_client(settings: Settings) -> EmbeddingClient:
    provider = normalize_provider(settings.embedding_provider, kind="Embedding")
    if not settings.embedding_model:
        raise ConfigError("缺少 EMBEDDING_MODEL，请在 .env 中设置")
    if not settings.embedding_api_key:
        raise ConfigError(
            "缺少 Embedding API Key，请在 .env 设置 EMBEDDING_API_KEY；"
            "智谱也可设置 ZHIPUAI_API_KEY"
        )
    if provider == "zhipu":
        return ZhipuEmbeddingClient(
            api_key=settings.embedding_api_key,
            model=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
            timeout=settings.embedding_timeout,
            max_retries=settings.embedding_max_retries,
            base_url=settings.embedding_base_url,
        )
    if not settings.embedding_base_url:
        raise ConfigError(
            "EMBEDDING_PROVIDER=openai_compatible 时必须设置 EMBEDDING_BASE_URL"
        )
    return OpenAICompatibleEmbeddingClient(
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        model=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
        timeout=settings.embedding_timeout,
        max_retries=settings.embedding_max_retries,
    )
