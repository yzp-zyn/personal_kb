import unittest
from dataclasses import replace
from pathlib import Path

from personal_kb.config import Settings
from personal_kb.errors import KnowledgeBaseError
from personal_kb.vector_store import (
    Retriever,
    build_index,
    load_index_status,
)
from tests._support import project_tmp


class FakeEmbeddings:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "南瓜" in text:
                vectors.append([1.0, 0.0])
            elif "prompt" in lowered:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.5, 0.5])
        return vectors


class VectorStoreTests(unittest.TestCase):
    def _prepare(self, data_dir: Path) -> Settings:
        settings = Settings(
            data_dir=data_dir,
            chunk_size=200,
            chunk_overlap=20,
            collection_name="test_pumpkin_kb",
            embedding_batch_size=1,
        )
        knowledge_dir = data_dir / "knowledge"
        knowledge_dir.mkdir(parents=True, exist_ok=True)
        (knowledge_dir / "pumpkin.md").write_text(
            "# 南瓜书\n\n南瓜书是对西瓜书公式的详细推导，适合机器学习入门。",
            encoding="utf-8",
        )
        (knowledge_dir / "prompt.md").write_text(
            "# Prompt Engineering\n\n"
            "Prompt Engineering for Developers 是面向开发者的提示工程教程。",
            encoding="utf-8",
        )
        return settings

    def test_build_index_and_search(self):
        with project_tmp() as data_dir:
            settings = self._prepare(data_dir)
            embeddings = FakeEmbeddings()

            stats = build_index(settings, embeddings)
            self.assertEqual(stats.files, 2)
            self.assertEqual(stats.chunks, 2)
            self.assertEqual(stats.dimension, 2)
            self.assertEqual(load_index_status(settings)["chunks"], 2)

            retriever = Retriever(settings, embedding_client=embeddings)
            self.assertEqual(retriever.count(), 2)
            hits = retriever.search("什么是南瓜书", k=2)
            self.assertEqual(len(hits), 2)
            self.assertIn("南瓜", hits[0].text)
            self.assertEqual(hits[0].source, "pumpkin.md")
            self.assertGreater(hits[0].score, hits[1].score)

            # 修改 embedding 模型后应提示重建索引，避免维度不一致。
            mismatch = replace(settings, embedding_model="other-model")
            with self.assertRaises(KnowledgeBaseError):
                Retriever(mismatch, embedding_client=embeddings).search("南瓜书")
            retriever._collection = None

    def test_build_index_rejects_empty_knowledge_base(self):
        with project_tmp() as data_dir:
            settings = Settings(
                data_dir=data_dir, collection_name="test_empty_kb"
            )
            (data_dir / "knowledge").mkdir(parents=True)
            with self.assertRaises(KnowledgeBaseError):
                build_index(settings, FakeEmbeddings())


if __name__ == "__main__":
    unittest.main()
