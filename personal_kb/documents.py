"""知识库文件加载、仓库元数据补全与文本切分。"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings
from .errors import KnowledgeBaseError
from .utils import read_json

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}


@dataclass(frozen=True)
class LoadedDocument:
    source: str
    text: str
    metadata: dict[str, Any]
    suffix: str


@dataclass(frozen=True)
class KnowledgeChunk:
    id: str
    text: str
    metadata: dict[str, Any]

    @property
    def source(self) -> str:
        return str(self.metadata.get("source") or "")


def load_repository_lookup(settings: Settings) -> dict[tuple[str, str], dict[str, str]]:
    """读取各组织 repositories.json，建立 (org, repo) -> 元数据 映射。"""
    lookup: dict[tuple[str, str], dict[str, str]] = {}
    meta_dir = settings.meta_dir
    if not meta_dir.exists():
        return lookup
    for path in sorted(meta_dir.glob("*/repositories.json")):
        data = read_json(path, {}) or {}
        org = str(data.get("org") or path.parent.name)
        repositories = data.get("repositories") or []
        if not isinstance(repositories, list):
            continue
        for repo in repositories:
            if not isinstance(repo, dict):
                continue
            name = str(repo.get("name") or "").strip()
            if not name:
                continue
            lookup[(org.lower(), name.lower())] = {
                "org": org,
                "repo": name,
                "url": str(repo.get("html_url") or ""),
                "description": str(repo.get("description") or ""),
            }
    return lookup


def _metadata_for_source(
    source: str, lookup: dict[tuple[str, str], dict[str, str]]
) -> dict[str, Any]:
    parts = Path(source).parts
    if len(parts) >= 3 and parts[0] == "readme_summary":
        org = parts[1]
        repo = Path(parts[-1]).stem
        metadata: dict[str, Any] = {"org": org, "repo": repo}
        info = lookup.get((org.lower(), repo.lower()))
        if info and info.get("url"):
            metadata["url"] = info["url"]
        return metadata
    return {}


def _read_text_file(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def _read_pdf_with_pypdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise KnowledgeBaseError(
            "读取 PDF 需要安装 pymupdf 或 pypdf，请执行 pip install -r requirements.txt"
        ) from exc
    try:
        reader = PdfReader(str(path))
        pages: list[str] = []
        for page in reader.pages:
            try:
                text = page.extract_text() or ""
            except Exception as exc:  # 单页失败不放弃整个文件
                logger.warning("PDF 页面解析失败（%s）：%s", path.name, exc)
                continue
            if text.strip():
                pages.append(text)
        return "\n\n".join(pages)
    except Exception as exc:
        raise KnowledgeBaseError(f"读取 PDF 失败（{path}）：{exc}") from exc


def _read_pdf_file(path: Path) -> str:
    # 优先 PyMuPDF：对教程中的中文 PDF 提取质量明显更好；失败时回退 pypdf。
    try:
        import pymupdf
    except ImportError:
        pymupdf = None
    if pymupdf is not None:
        try:
            with pymupdf.open(str(path)) as document:
                pages = [page.get_text() or "" for page in document]
            return "\n\n".join(page for page in pages if page.strip())
        except Exception as exc:
            logger.warning(
                "PyMuPDF 读取 PDF 失败（%s），改用 pypdf：%s", path, exc
            )
    return _read_pdf_with_pypdf(path)


def _iter_knowledge_files(knowledge_dir: Path) -> list[Path]:
    if not knowledge_dir.exists():
        return []
    files: list[Path] = []
    for path in sorted(knowledge_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part.startswith(".") for part in path.relative_to(knowledge_dir).parts):
            continue
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        files.append(path)
    return files


def load_knowledge_documents(settings: Settings) -> list[LoadedDocument]:
    """加载 knowledge 目录下所有支持的文档，返回相对路径与补全后的元数据。"""
    knowledge_dir = settings.knowledge_dir
    lookup = load_repository_lookup(settings)
    documents: list[LoadedDocument] = []
    for path in _iter_knowledge_files(knowledge_dir):
        relative_source = path.relative_to(knowledge_dir).as_posix()
        try:
            if path.suffix.lower() == ".pdf":
                text = _read_pdf_file(path)
            else:
                text = _read_text_file(path)
        except Exception as exc:
            logger.warning("跳过无法读取的知识库文件 %s：%s", relative_source, exc)
            continue
        text = text.strip()
        if not text:
            logger.warning("跳过空文档：%s", relative_source)
            continue
        documents.append(
            LoadedDocument(
                source=relative_source,
                text=text,
                metadata=_metadata_for_source(relative_source, lookup),
                suffix=path.suffix.lower(),
            )
        )
    logger.info("从 %s 读取到 %d 个知识库文件", knowledge_dir, len(documents))
    return documents


def make_splitter(settings: Settings) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        keep_separator=True,
        separators=[
            "\n\n",
            "\n",
            "。",
            "！",
            "？",
            "；",
            ". ",
            "! ",
            "? ",
            "; ",
            "，",
            ", ",
            " ",
            "",
        ],
    )


def split_documents(
    documents: list[LoadedDocument], settings: Settings
) -> list[KnowledgeChunk]:
    splitter = make_splitter(settings)
    chunks: list[KnowledgeChunk] = []
    for document in documents:
        pieces = [piece.strip() for piece in splitter.split_text(document.text)]
        pieces = [piece for piece in pieces if piece]
        total_chunks = len(pieces)
        for index, piece in enumerate(pieces):
            metadata = dict(document.metadata)
            metadata.update(
                {
                    "source": document.source,
                    "chunk_index": index,
                    "total_chunks": total_chunks,
                }
            )
            chunk_id = hashlib.sha1(
                f"{document.source}:{index}".encode("utf-8")
            ).hexdigest()
            chunks.append(
                KnowledgeChunk(id=chunk_id, text=piece, metadata=metadata)
            )
    return chunks


def load_knowledge_chunks(
    settings: Settings,
) -> tuple[list[LoadedDocument], list[KnowledgeChunk]]:
    documents = load_knowledge_documents(settings)
    return documents, split_documents(documents, settings)
