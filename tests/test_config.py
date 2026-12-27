import os
import unittest
from pathlib import Path
from unittest.mock import patch

from tests._support import project_tmp

from personal_kb.config import load_settings
from personal_kb.errors import ConfigError


class ConfigTests(unittest.TestCase):
    def test_zhipu_key_is_reused_for_embeddings(self):
        with project_tmp() as tmp:
            env = {
                "LLM_PROVIDER": "zhipu",
                "LLM_MODEL": "glm-4-flash",
                "ZHIPUAI_API_KEY": "test-key",
                "EMBEDDING_PROVIDER": "",
                "EMBEDDING_MODEL": "",
                "PKB_DATA_DIR": str(tmp),
            }
            with patch.dict(os.environ, env, clear=True):
                settings = load_settings(Path(tmp) / "missing.env")
            self.assertEqual(settings.llm_provider, "zhipu")
            self.assertEqual(settings.embedding_provider, "zhipu")
            self.assertEqual(settings.embedding_model, "embedding-3")
            self.assertEqual(settings.llm_api_key, "test-key")
            self.assertEqual(settings.embedding_api_key, "test-key")
            self.assertEqual(settings.data_dir, Path(tmp).resolve())

    def test_openai_compatible_provider_reuses_llm_base_url(self):
        with project_tmp() as tmp:
            env = {
                "LLM_PROVIDER": "openai_compatible",
                "LLM_BASE_URL": "https://api.deepseek.com",
                "LLM_MODEL": "deepseek-chat",
                "LLM_API_KEY": "llm-key",
                "EMBEDDING_PROVIDER": "openai_compatible",
                "EMBEDDING_MODEL": "text-embedding-3-small",
                "OPENAI_API_KEY": "embedding-key",
                "EMBEDDING_BASE_URL": "",
                "PKB_DATA_DIR": str(tmp),
            }
            with patch.dict(os.environ, env, clear=True):
                settings = load_settings(Path(tmp) / "missing.env")
            self.assertEqual(settings.llm_provider, "openai_compatible")
            self.assertEqual(settings.llm_base_url, "https://api.deepseek.com")
            self.assertEqual(
                settings.embedding_base_url, "https://api.deepseek.com"
            )
            self.assertEqual(settings.embedding_api_key, "embedding-key")

    def test_invalid_chunk_overlap_is_rejected(self):
        with project_tmp() as tmp:
            env = {
                "CHUNK_SIZE": "100",
                "CHUNK_OVERLAP": "100",
                "PKB_DATA_DIR": str(tmp),
            }
            with patch.dict(os.environ, env, clear=True):
                with self.assertRaises(ConfigError):
                    load_settings(Path(tmp) / "missing.env")

    def test_invalid_provider_is_rejected(self):
        with project_tmp() as tmp:
            env = {"LLM_PROVIDER": "unknown", "PKB_DATA_DIR": str(tmp)}
            with patch.dict(os.environ, env, clear=True):
                with self.assertRaises(ConfigError):
                    load_settings(Path(tmp) / "missing.env")


if __name__ == "__main__":
    unittest.main()
