"""Personal KB 的命令行入口。"""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__
from .config import Settings, load_settings
from .documents import SUPPORTED_SUFFIXES
from .errors import GitHubError, PersonalKBError
from .github_source import fetch_repositories, load_repositories
from .logging_utils import setup_logging
from .providers import build_embedding_client
from .rag import RagAssistant
from .summarize import summarize_repositories
from .vector_store import Retriever, build_index, load_index_status

logger = logging.getLogger(__name__)


def _parse_repo_names(value: str | None) -> list[str] | None:
    if not value:
        return None
    names = [name.strip() for name in value.split(",") if name.strip()]
    return names or None


def _print_fetch_stats(stats) -> None:
    print(
        f"抓取完成：组织 {stats.org}，目标 {stats.targeted}，下载 {stats.downloaded}，"
        f"跳过 {stats.skipped}，无 README {stats.missing}，空 README {stats.empty}，"
        f"失败 {stats.failed}，耗时 {stats.elapsed_seconds:.2f}s"
    )


def _print_summary_stats(stats) -> None:
    print(
        f"摘要完成：组织 {stats.org}，目标 {stats.targeted}，新生成 {stats.generated}，"
        f"跳过 {stats.skipped}，缺少 README {stats.missing_readme}，"
        f"空文本 {stats.empty_text}，失败 {stats.failed}，耗时 {stats.elapsed_seconds:.2f}s"
    )


def _print_index_stats(stats) -> None:
    print(
        f"索引完成：{stats.files} 个文件，{stats.chunks} 个片段，"
        f"向量维度 {stats.dimension}，collection={stats.collection}，"
        f"耗时 {stats.elapsed_seconds:.2f}s"
    )


def _cmd_fetch(args, settings: Settings) -> int:
    stats = fetch_repositories(
        settings,
        args.org or settings.org,
        limit=args.limit,
        repo_names=_parse_repo_names(args.repos),
        force=args.force,
    )
    _print_fetch_stats(stats)
    return 0


def _cmd_summarize(args, settings: Settings) -> int:
    stats = summarize_repositories(
        settings,
        args.org or settings.org,
        limit=args.limit,
        repo_names=_parse_repo_names(args.repos),
        force=args.force,
        delay=args.delay,
    )
    _print_summary_stats(stats)
    return 0


def _cmd_index(args, settings: Settings) -> int:
    stats = build_index(settings, build_embedding_client(settings))
    _print_index_stats(stats)
    return 0


def _cmd_search(args, settings: Settings) -> int:
    retriever = Retriever(settings)
    hits = retriever.search(args.query, args.top_k)
    if not hits:
        print("未检索到相关内容。")
        return 0
    print(f"检索到 {len(hits)} 个片段：")
    for number, hit in enumerate(hits, 1):
        print(
            f"\n[{number}] {hit.label}（{hit.source}，相关度 {hit.score:.2f}）"
        )
        if hit.url:
            print(f"    {hit.url}")
        snippet = hit.text if len(hit.text) <= 600 else hit.text[:600] + "……"
        print(snippet)
    return 0


def _cmd_ask(args, settings: Settings) -> int:
    assistant = RagAssistant(settings)
    result = assistant.answer(args.question, k=args.top_k)
    print(result.answer)
    if result.sources:
        print("\n参考来源：")
        for number, hit in enumerate(result.sources, 1):
            line = f"  [{number}] {hit.label} | {hit.source} | 相关度 {hit.score:.2f}"
            if hit.url:
                line += f" | {hit.url}"
            print(line)
    return 0


def _cmd_build(args, settings: Settings) -> int:
    org = args.org or settings.org
    repo_names = _parse_repo_names(args.repos)
    fetch_stats = fetch_repositories(
        settings,
        org,
        limit=args.limit,
        repo_names=repo_names,
        force=args.force,
    )
    _print_fetch_stats(fetch_stats)
    summary_stats = summarize_repositories(
        settings,
        org,
        limit=args.limit,
        repo_names=repo_names,
        force=args.force,
        delay=args.delay,
    )
    _print_summary_stats(summary_stats)
    index_stats = build_index(settings, build_embedding_client(settings))
    _print_index_stats(index_stats)
    return 0


def _count_knowledge_files(settings: Settings) -> int:
    root = settings.knowledge_dir
    if not root.exists():
        return 0
    count = 0
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            count += 1
    return count


def _cmd_stats(args, settings: Settings) -> int:
    org = args.org or settings.org
    repositories_count = 0
    repository_error = ""
    try:
        repositories_count = len(load_repositories(settings, org))
    except GitHubError as exc:
        repository_error = str(exc)
    readme_count = len(list(settings.org_raw_dir(org).glob("*/README.md")))
    summary_count = len(list(settings.summary_dir(org).glob("*.md")))
    index_status = load_index_status(settings)

    print("配置")
    print(f"  组织: {org}")
    print(f"  数据目录: {settings.data_dir}")
    print(f"  对话模型: {settings.llm_provider} / {settings.llm_model}")
    print(f"  向量模型: {settings.embedding_provider} / {settings.embedding_model}")
    print("数据")
    if repository_error:
        print("  GitHub 仓库清单: 未抓取")
    else:
        print(f"  GitHub 仓库: {repositories_count}")
    print(f"  README: {readme_count}")
    print(f"  README 摘要: {summary_count}")
    print(f"  知识库文件（md/txt/pdf）: {_count_knowledge_files(settings)}")
    print("索引")
    if index_status:
        print(f"  状态: 已构建（{index_status.get('built_at', '未知时间')}）")
        print(f"  collection: {index_status.get('collection', '')}")
        print(f"  片段数: {index_status.get('chunks', '未知')}")
        print(f"  向量维度: {index_status.get('embedding_dimension', '未知')}")
    else:
        print("  状态: 未构建")
    return 0


def _add_org_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--org", default=None, help="GitHub 组织（默认 GITHUB_ORG）")
    parser.add_argument("--limit", type=int, default=None, help="只处理排序后的前 N 个仓库")
    parser.add_argument("--repos", default=None, help="只处理指定仓库，逗号分隔")
    parser.add_argument("--force", action="store_true", help="忽略已有结果，重新处理")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pkb",
        description="Personal KB：从 GitHub README 或本地文档构建可检索的个人知识库。",
    )
    parser.add_argument(
        "--env-file", default=None, help="指定 .env 文件路径（默认项目根目录 .env）"
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="日志级别（默认读取 PKB_LOG_LEVEL）",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(
        dest="command", required=True, metavar="COMMAND"
    )

    fetch = subparsers.add_parser("fetch", help="抓取 GitHub 仓库清单和 README")
    _add_org_options(fetch)
    fetch.set_defaults(func=_cmd_fetch)

    summarize = subparsers.add_parser("summarize", help="用大模型生成 README 摘要")
    _add_org_options(summarize)
    summarize.add_argument(
        "--delay",
        type=float,
        default=None,
        help="每次模型调用后的等待秒数（默认 SUMMARY_DELAY_SECONDS）",
    )
    summarize.set_defaults(func=_cmd_summarize)

    index = subparsers.add_parser("index", help="切分知识库文档并重建 Chroma 索引")
    index.set_defaults(func=_cmd_index)

    search = subparsers.add_parser("search", help="语义检索，不调用对话模型")
    search.add_argument("query", help="检索问题")
    search.add_argument(
        "-k", "--top-k", type=int, default=None, help="返回片段数（默认 RETRIEVAL_K）"
    )
    search.set_defaults(func=_cmd_search)

    ask = subparsers.add_parser("ask", help="基于知识库回答问题")
    ask.add_argument("question", help="问题")
    ask.add_argument(
        "-k", "--top-k", type=int, default=None, help="检索片段数（默认 RETRIEVAL_K）"
    )
    ask.set_defaults(func=_cmd_ask)

    build = subparsers.add_parser(
        "build", help="一键执行：fetch → summarize → index"
    )
    _add_org_options(build)
    build.add_argument(
        "--delay",
        type=float,
        default=None,
        help="每次模型调用后的等待秒数（默认 SUMMARY_DELAY_SECONDS）",
    )
    build.set_defaults(func=_cmd_build)

    stats = subparsers.add_parser("stats", help="查看当前数据与索引状态")
    stats.add_argument("--org", default=None)
    stats.set_defaults(func=_cmd_stats)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = load_settings(args.env_file, log_level=args.log_level)
    except PersonalKBError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2
    setup_logging(settings.log_level, settings.logs_dir / "pkb.log")

    try:
        return int(args.func(args, settings))
    except KeyboardInterrupt:
        logger.warning("用户中断")
        return 130
    except PersonalKBError as exc:
        logger.error("%s", exc)
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        logger.error("%s", exc)
        print(f"参数错误：{exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # 兜底：日志里保留完整 traceback
        logger.exception("未预期错误")
        print(
            f"未预期错误：{exc}\n详细信息见日志：{settings.logs_dir / 'pkb.log'}",
            file=sys.stderr,
        )
        return 1
