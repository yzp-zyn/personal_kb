"""Chroma 向量索引构建与语义检索。"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from .config import Settings, normalize_provider
from .documents import load_knowledge_chunks
from .errors import KnowledgeBaseError
from .providers import EmbeddingClient, build_embedding_client
from .utils import atomic_write_json, now_iso, read_json

logger = logging.getLogger(__name__)


@dataclass
class IndexStats:
    files: int
    chunks: int
    dimension: int
    collection: str
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    text: str
    source: str
    repo: str
    url: str
    distance: float
    score: float
    chunk_index: int

    @property
    def label(self) -> str:
        if self.repo:
            return self.repo
        return Path(self.source).stem or self.source or "未知来源"


def load_index_status(settings: Settings) -> dict[str, Any]:
    return read_json(settings.meta_dir / "index_status.json", {}) or {}


def _make_client(settings: Settings):
    settings.vector_dir.parent.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(settings.vector_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def _collection_names(client) -> set[str]:
    names: set[str] = set()
    for item in client.list_collections():
        if isinstance(item, str):
            names.add(item)
        else:
            name = getattr(item, "name", None)
            if name:
                names.add(str(name))
    return names


def build_index(
    settings: Settings,
    embedding_client: EmbeddingClient | None = None,
) -> IndexStats:
    """全量重建向量索引。

    每次都会删除同名 collection 后重建，避免历史残留片段与重复 ID。
    """
    started = time.time()
    documents, chunks = load_knowledge_chunks(settings)
    if not chunks:
        raise KnowledgeBaseError(
            "知识库为空：请先在 data/knowledge 放入 .md/.txt/.pdf 文档，"
            "或运行 fetch + summarize 生成 README 摘要。"
        )
    if embedding_client is None:
        embedding_client = build_embedding_client(settings)

    client = _make_client(settings)
    if settings.collection_name in _collection_names(client):
        client.delete_collection(settings.collection_name)
    collection = client.get_or_create_collection(
        name=settings.collection_name,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )

    batch_size = max(1, settings.embedding_batch_size)
    dimensions: set[int] = set()
    total = len(chunks)
    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        texts = [chunk.text for chunk in batch]
        embeddings = embedding_client.embed(texts)
        if len(embeddings) != len(batch):
            raise KnowledgeBaseError(
                f"embedding 数量不匹配：片段 {len(batch)}，向量 {len(embeddings)}"
            )
        batch_dimensions = {len(vector) for vector in embeddings}
        if len(batch_dimensions) != 1:
            raise KnowledgeBaseError(f"embedding 维度不一致：{sorted(batch_dimensions)}")
        dimensions.update(batch_dimensions)
        collection.add(
            ids=[chunk.id for chunk in batch],
            documents=texts,
            metadatas=[chunk.metadata for chunk in batch],
            embeddings=embeddings,
        )
        logger.info("已索引 %d/%d 个片段", min(start + batch_size, total), total)

    dimension = next(iter(dimensions)) if dimensions else 0
    elapsed = round(time.time() - started, 2)
    stats = IndexStats(
        files=len(documents),
        chunks=total,
        dimension=dimension,
        collection=settings.collection_name,
        elapsed_seconds=elapsed,
    )
    atomic_write_json(
        settings.meta_dir / "index_status.json",
        {
            "built_at": now_iso(),
            "collection": settings.collection_name,
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.embedding_model,
            "embedding_dimension": dimension,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "documents": len(documents),
            "chunks": total,
            "files": [document.source for document in documents],
            "elapsed_seconds": elapsed,
        },
    )
    logger.info(
        "索引构建完成：%d 个文件，%d 个片段，向量维度 %d",
        stats.files,
        stats.chunks,
        stats.dimension,
    )
    return stats


class Retriever:
    """把问题向量化后在 Chroma 中取 top-k 片段。"""

    def __init__(
        self,
        settings: Settings,
        embedding_client: EmbeddingClient | None = None,
    ) -> None:
        self.settings = settings
        self.embedding_client = embedding_client or build_embedding_client(settings)
        self._collection = None

    def _get_collection(self):
        if self._collection is not None:
            return self._collection
        status = load_index_status(self.settings)
        if status:
            stored_provider = normalize_provider(
                str(status.get("embedding_provider") or "zhipu"),
                kind="Embedding",
            )
            configured_provider = normalize_provider(
                self.settings.embedding_provider, kind="Embedding"
            )
            stored_model = str(status.get("embedding_model") or "")
            if (
                stored_provider != configured_provider
                or stored_model != self.settings.embedding_model
            ):
                raise KnowledgeBaseError(
                    "索引使用的 embedding 模型与当前配置不一致："
                    f"索引={stored_provider}/{stored_model}，"
                    f"当前={configured_provider}/{self.settings.embedding_model}。"
                    "请重新运行 python -m personal_kb index。"
                )
        client = _make_client(self.settings)
        try:
            self._collection = client.get_collection(
                name=self.settings.collection_name,
                embedding_function=None,
            )
        except Exception as exc:
            raise KnowledgeBaseError(
                "未找到向量索引。请先运行：python -m personal_kb index"
            ) from exc
        return self._collection

    def count(self) -> int:
        return int(self._get_collection().count())

    def search(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        query = (query or "").strip()
        if not query:
            return []
        top_k = self.settings.retrieval_k if k is None else k
        if top_k <= 0:
            raise ValueError("k 必须大于 0")
        collection = self._get_collection()
        count = collection.count()
        if count == 0:
            return []
        vectors = self.embedding_client.embed([query])
        if not vectors:
            raise KnowledgeBaseError("查询向量生成失败")
        vector = vectors[0]
        status = load_index_status(self.settings)
        expected_dimension = status.get("embedding_dimension")
        if expected_dimension and len(vector) != int(expected_dimension):
            raise KnowledgeBaseError(
                f"查询向量维度 {len(vector)} 与索引维度 {expected_dimension} 不一致，"
                "请检查 EMBEDDING_MODEL 后重新运行 python -m personal_kb index。"
            )
        try:
            result = collection.query(
                query_embeddings=[vector],
                n_results=min(top_k, count),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise KnowledgeBaseError(f"向量检索失败：{exc}") from exc

        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[RetrievedChunk] = []
        for position, text in enumerate(documents):
            metadata = metadatas[position] if position < len(metadatas) else {}
            metadata = metadata or {}
            distance = (
                float(distances[position])
                if position < len(distances) and distances[position] is not None
                else 1.0
            )
            score = max(0.0, min(1.0, 1.0 - distance))
            hits.append(
                RetrievedChunk(
                    id=str(ids[position]) if position < len(ids) else "",
                    text=str(text or ""),
                    source=str(metadata.get("source") or ""),
                    repo=str(metadata.get("repo") or ""),
                    url=str(metadata.get("url") or ""),
                    distance=distance,
                    score=score,
                    chunk_index=int(metadata.get("chunk_index") or 0),
                )
            )
        return hits
