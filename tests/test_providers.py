import unittest

from personal_kb.config import Settings
from personal_kb.errors import ConfigError
from personal_kb.providers import (
    _extract_text_content,
    _is_retryable,
    build_chat_client,
    build_embedding_client,
)


class _ResponseError(Exception):
    def __init__(self, status_code):
        super().__init__(f"http {status_code}")
        self.status_code = status_code


class ProviderTests(unittest.TestCase):
    def test_extract_text_content(self):
        self.assertEqual(_extract_text_content("hello"), "hello")
        self.assertEqual(
            _extract_text_content(
                [
                    {"type": "text", "text": "a"},
                    {"type": "text", "text": "b"},
                ]
            ),
            "ab",
        )

    def test_build_chat_client_requires_key(self):
        settings = Settings(
            llm_provider="zhipu",
            llm_model="glm-4-flash",
            llm_api_key="",
        )
        with self.assertRaises(ConfigError):
            build_chat_client(settings)

    def test_openai_compatible_requires_base_url(self):
        settings = Settings(
            llm_provider="openai_compatible",
            llm_model="deepseek-chat",
            llm_api_key="key",
            llm_base_url=None,
        )
        with self.assertRaises(ConfigError):
            build_chat_client(settings)

    def test_build_embedding_client_requires_key(self):
        settings = Settings(
            embedding_provider="zhipu",
            embedding_model="embedding-3",
            embedding_api_key="",
        )
        with self.assertRaises(ConfigError):
            build_embedding_client(settings)

    def test_retryable_classification(self):
        self.assertTrue(_is_retryable(_ResponseError(429)))
        self.assertTrue(_is_retryable(_ResponseError(503)))
        self.assertFalse(_is_retryable(_ResponseError(401)))


if __name__ == "__main__":
    unittest.main()
