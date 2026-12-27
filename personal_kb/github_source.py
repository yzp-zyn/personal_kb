"""从 GitHub 组织抓取仓库列表与 README。"""

from __future__ import annotations

import base64
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

import requests

from .config import Settings
from .errors import GitHubError
from .utils import atomic_write_json, atomic_write_text, now_iso, read_json, safe_name

logger = logging.getLogger(__name__)

API_ROOT = "https://api.github.com"
USER_AGENT = "personal-kb/0.1"

_REPO_FIELDS = (
    "name",
    "full_name",
    "description",
    "html_url",
    "default_branch",
    "language",
    "topics",
    "stargazers_count",
    "forks_count",
    "archived",
    "fork",
    "updated_at",
    "pushed_at",
)


@dataclass
class FetchStats:
    org: str
    total_repositories: int = 0
    targeted: int = 0
    downloaded: int = 0
    skipped: int = 0
    missing: int = 0
    empty: int = 0
    failed: int = 0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pick_repo(raw: dict[str, Any]) -> dict[str, Any]:
    return {key: raw.get(key) for key in _REPO_FIELDS}


def _rate_limit_message(response: Any) -> str:
    headers = getattr(response, "headers", {}) or {}
    reset = headers.get("X-RateLimit-Reset")
    if reset:
        try:
            reset_at = datetime.fromtimestamp(
                int(reset), tz=timezone.utc
            ).astimezone()
            when = reset_at.strftime("%Y-%m-%d %H:%M:%S %Z")
            return (
                "GitHub API 已触发限流，额度预计在 "
                f"{when} 重置。请配置 GITHUB_TOKEN 提高额度（认证后 5000 次/小时）。"
            )
        except (TypeError, ValueError, OverflowError):
            pass
    retry_after = headers.get("Retry-After")
    if retry_after:
        return f"GitHub API 限流，Retry-After={retry_after} 秒。"
    return "GitHub API 限流（HTTP 403/429）。请配置 GITHUB_TOKEN 后重试。"


class GitHubClient:
    """GitHub REST API 的小型封装，兼容注入 session 便于测试。"""

    def __init__(
        self,
        token: str | None = None,
        *,
        timeout: float = 30.0,
        max_retries: int = 3,
        session: Any = None,
    ) -> None:
        self.session = session or requests.Session()
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.session.headers.update(
            {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": USER_AGENT,
            }
        )
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    def _get(self, url: str, *, params: dict[str, Any] | None = None) -> Any:
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.session.get(
                    url, params=params, timeout=self.timeout
                )
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise GitHubError(f"请求 GitHub 失败：{exc}") from exc
                wait = min(2 ** (attempt - 1), 8)
                logger.warning(
                    "GitHub 请求异常（%d/%d）：%s；%.1f 秒后重试",
                    attempt,
                    self.max_retries,
                    exc,
                    wait,
                )
                time.sleep(wait)
                continue

            headers = getattr(response, "headers", {}) or {}
            if response.status_code >= 500:
                if attempt < self.max_retries:
                    wait = min(2 ** (attempt - 1), 8)
                    logger.warning(
                        "GitHub 返回 %s（%d/%d），%.1f 秒后重试",
                        response.status_code,
                        attempt,
                        self.max_retries,
                        wait,
                    )
                    time.sleep(wait)
                    continue
                raise GitHubError(
                    f"GitHub 服务异常（HTTP {response.status_code}）："
                    f"{str(getattr(response, 'text', ''))[:200]}"
                )

            if response.status_code in {403, 429}:
                retry_after = headers.get("Retry-After")
                if retry_after and attempt < self.max_retries:
                    try:
                        wait = int(retry_after)
                    except (TypeError, ValueError):
                        wait = -1
                    if 0 <= wait <= 60:
                        logger.warning(
                            "GitHub 限流，等待 Retry-After=%s 秒", wait
                        )
                        time.sleep(wait)
                        continue
                if str(headers.get("X-RateLimit-Remaining")) == "0":
                    raise GitHubError(_rate_limit_message(response))
                raise GitHubError(
                    f"GitHub 拒绝请求（HTTP {response.status_code}）："
                    f"{str(getattr(response, 'text', ''))[:200]}。"
                    "请检查 GITHUB_TOKEN 权限或稍后重试。"
                )

            if response.status_code == 401:
                raise GitHubError("GitHub Token 无效或已过期，请检查 GITHUB_TOKEN。")

            return response

        raise GitHubError(f"请求 GitHub 失败：{last_error}")

    def list_org_repos(
        self, org: str, *, per_page: int = 100, max_pages: int = 100
    ) -> list[dict[str, Any]]:
        """分页获取组织全部仓库。GitHub 的 page 从 1 开始，per_page 最大 100。"""
        per_page = max(1, min(per_page, 100))
        url = f"{API_ROOT}/orgs/{org}/repos"
        all_repos: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            response = self._get(
                url,
                params={
                    "per_page": per_page,
                    "page": page,
                    "type": "all",
                },
            )
            if response.status_code == 404:
                raise GitHubError(f"GitHub 组织不存在：{org}")
            if response.status_code != 200:
                raise GitHubError(
                    f"获取仓库列表失败（HTTP {response.status_code}）："
                    f"{str(getattr(response, 'text', ''))[:200]}"
                )
            try:
                data = response.json()
            except ValueError as exc:
                raise GitHubError("GitHub 仓库列表不是合法 JSON") from exc
            if not isinstance(data, list):
                raise GitHubError("GitHub 仓库列表格式异常")
            all_repos.extend(
                _pick_repo(repo) for repo in data if isinstance(repo, dict)
            )
            if len(data) < per_page:
                break
        else:
            logger.warning("仓库分页达到 max_pages=%s，可能仍有仓库未抓取", max_pages)
        return sorted(
            all_repos, key=lambda repo: str(repo.get("name") or "").lower()
        )

    def fetch_readme(self, org: str, repo: str) -> str | None:
        """返回 README 文本；仓库没有 README 时返回 None。"""
        url = f"{API_ROOT}/repos/{org}/{repo}/readme"
        response = self._get(url)
        if response.status_code == 404:
            return None
        if response.status_code != 200:
            raise GitHubError(
                f"获取 {org}/{repo} README 失败（HTTP {response.status_code}）："
                f"{str(getattr(response, 'text', ''))[:200]}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise GitHubError(f"{org}/{repo} README 返回的不是合法 JSON") from exc
        content = data.get("content") if isinstance(data, dict) else None
        if not content:
            return ""
        if data.get("encoding", "base64") == "base64":
            try:
                raw = base64.b64decode(content)
            except Exception as exc:
                raise GitHubError(f"{org}/{repo} README base64 解码失败") from exc
            return raw.decode("utf-8-sig", errors="replace")
        return str(content)


def _normalize_repo_filter(repo_names: Iterable[str] | None) -> set[str]:
    return {str(name).strip().lower() for name in (repo_names or []) if str(name).strip()}


def fetch_repositories(
    settings: Settings,
    org: str | None = None,
    *,
    limit: int | None = None,
    repo_names: Sequence[str] | None = None,
    force: bool = False,
    client: GitHubClient | None = None,
) -> FetchStats:
    """获取组织仓库元数据，并把 README 写入 data/raw/<org>/<repo>/README.md。"""
    org = org or settings.org
    if limit is not None and limit <= 0:
        raise ValueError("limit 必须大于 0")
    started = time.time()
    client = client or GitHubClient(token=settings.github_token)

    if not settings.github_token:
        logger.warning(
            "未配置 GITHUB_TOKEN，匿名请求限额约 60 次/小时；抓取完整组织通常会触发限流。"
        )

    all_repos = client.list_org_repos(org)
    metadata_dir = settings.org_meta_dir(org)
    atomic_write_json(
        metadata_dir / "repositories.json",
        {
            "org": org,
            "fetched_at": now_iso(),
            "count": len(all_repos),
            "repositories": all_repos,
        },
    )
    atomic_write_text(
        metadata_dir / "repositories.txt",
        "\n".join(str(repo.get("name") or "") for repo in all_repos) + "\n",
    )

    stats = FetchStats(org=org, total_repositories=len(all_repos))
    targets: list[dict[str, Any]] = list(all_repos)
    wanted = _normalize_repo_filter(repo_names)
    if wanted:
        targets = [
            repo
            for repo in targets
            if str(repo.get("name") or "").lower() in wanted
        ]
        found = {str(repo.get("name") or "").lower() for repo in targets}
        for missing_name in sorted(wanted - found):
            logger.warning("组织 %s 中找不到仓库：%s", org, missing_name)
    if limit is not None:
        targets = targets[:limit]
    stats.targeted = len(targets)

    items: dict[str, dict[str, Any]] = {}
    for index, repo in enumerate(targets, start=1):
        repo_name = str(repo.get("name") or "").strip()
        if not repo_name:
            continue
        readme_path = settings.org_raw_dir(org) / safe_name(repo_name) / "README.md"
        relative_path = readme_path.relative_to(settings.data_dir).as_posix()
        item: dict[str, Any] = {
            "status": "pending",
            "path": relative_path,
        }
        if readme_path.exists() and not force:
            stats.skipped += 1
            item["status"] = "skipped_existing"
            items[repo_name] = item
            logger.info("[%d/%d] 跳过已存在 README：%s", index, len(targets), repo_name)
            continue
        try:
            content = client.fetch_readme(org, repo_name)
        except Exception as exc:
            stats.failed += 1
            item["status"] = "error"
            item["error"] = str(exc)
            items[repo_name] = item
            logger.error("[%d/%d] 获取 %s 失败：%s", index, len(targets), repo_name, exc)
            continue
        if content is None:
            stats.missing += 1
            item["status"] = "missing_readme"
            items[repo_name] = item
            logger.info("[%d/%d] %s 没有 README", index, len(targets), repo_name)
            continue
        if not content.strip():
            stats.empty += 1
            item["status"] = "empty_readme"
            items[repo_name] = item
            logger.info("[%d/%d] %s 的 README 为空", index, len(targets), repo_name)
            continue
        atomic_write_text(readme_path, content)
        stats.downloaded += 1
        item["status"] = "downloaded"
        items[repo_name] = item
        logger.info("[%d/%d] 已下载 README：%s", index, len(targets), repo_name)

    stats.elapsed_seconds = round(time.time() - started, 2)
    atomic_write_json(
        metadata_dir / "fetch_status.json",
        {
            "org": org,
            "fetched_at": now_iso(),
            "force": force,
            "stats": stats.to_dict(),
            "items": items,
        },
    )
    logger.info(
        "抓取完成：目标 %d，下载 %d，跳过 %d，无 README %d，空 README %d，失败 %d",
        stats.targeted,
        stats.downloaded,
        stats.skipped,
        stats.missing,
        stats.empty,
        stats.failed,
    )
    return stats


def load_repositories(settings: Settings, org: str | None = None) -> list[dict[str, Any]]:
    """读取 fetch 阶段保存的仓库清单。"""
    org = org or settings.org
    path = settings.org_meta_dir(org) / "repositories.json"
    data = read_json(path, None)
    if data is None:
        raise GitHubError(
            f"找不到仓库清单 {path}。请先运行：python -m personal_kb fetch --org {org}"
        )
    repositories = data.get("repositories") if isinstance(data, dict) else None
    if not isinstance(repositories, list):
        raise GitHubError(f"仓库清单格式异常：{path}")
    return repositories
