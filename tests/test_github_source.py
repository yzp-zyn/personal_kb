import base64
import json
import unittest

from personal_kb.config import Settings
from personal_kb.github_source import (
    GitHubClient,
    fetch_repositories,
    load_repositories,
)
from tests._support import project_tmp


class FakeResponse:
    def __init__(self, status_code, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    @property
    def text(self):
        return json.dumps(self._payload, ensure_ascii=False)

    @classmethod
    def readme(cls, text):
        return cls(
            200,
            {
                "content": base64.b64encode(text.encode("utf-8")).decode("ascii"),
                "encoding": "base64",
            },
        )


class FakeSession:
    def __init__(self, responses):
        self.headers = {}
        self.calls = []
        self._responses = list(responses)

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        return self._responses.pop(0)


class StubGitHubClient:
    def __init__(self):
        self.readme_calls = []

    def list_org_repos(self, org):
        return [
            {
                "name": "alpha",
                "full_name": f"{org}/alpha",
                "html_url": f"https://github.com/{org}/alpha",
            },
            {
                "name": "beta",
                "full_name": f"{org}/beta",
                "html_url": f"https://github.com/{org}/beta",
            },
            {
                "name": "gamma",
                "full_name": f"{org}/gamma",
                "html_url": f"https://github.com/{org}/gamma",
            },
        ]

    def fetch_readme(self, org, repo):
        self.readme_calls.append(repo)
        if repo == "beta":
            return None
        return f"# {repo}\n\nreadme for {repo}"


class GitHubSourceTests(unittest.TestCase):
    def test_list_org_repos_paginates_and_sorts(self):
        page_one = [
            {"name": f"repo-{index:03d}", "full_name": f"org/repo-{index:03d}"}
            for index in range(100)
        ]
        page_two = [
            {"name": "repo-100", "full_name": "org/repo-100"},
            {"name": "repo-101", "full_name": "org/repo-101"},
        ]
        session = FakeSession(
            [FakeResponse(200, page_one), FakeResponse(200, page_two)]
        )
        client = GitHubClient(token="test-token", session=session)

        repos = client.list_org_repos("org")

        self.assertEqual(len(repos), 102)
        self.assertEqual([repo["name"] for repo in repos[:2]], ["repo-000", "repo-001"])
        self.assertEqual([repo["name"] for repo in repos[-2:]], ["repo-100", "repo-101"])
        self.assertEqual(session.calls[0]["params"]["page"], 1)
        self.assertEqual(session.calls[1]["params"]["page"], 2)
        self.assertEqual(session.calls[0]["params"]["per_page"], 100)
        self.assertEqual(session.headers["Authorization"], "Bearer test-token")

    def test_fetch_readme_decodes_base64_and_handles_404(self):
        session = FakeSession(
            [FakeResponse.readme("# Hello\n正文"), FakeResponse(404, {"message": "Not Found"})]
        )
        client = GitHubClient(session=session)
        self.assertEqual(client.fetch_readme("org", "repo"), "# Hello\n正文")
        self.assertIsNone(client.fetch_readme("org", "missing"))

    def test_fetch_repositories_writes_files_and_manifests(self):
        with project_tmp() as tmp:
            settings = Settings(data_dir=tmp, org="demo-org")
            client = StubGitHubClient()

            stats = fetch_repositories(
                settings, "demo-org", limit=2, client=client
            )

            self.assertEqual(stats.total_repositories, 3)
            self.assertEqual(stats.targeted, 2)
            self.assertEqual(stats.downloaded, 1)
            self.assertEqual(stats.missing, 1)
            self.assertEqual(client.readme_calls, ["alpha", "beta"])
            readme = tmp / "raw" / "demo-org" / "alpha" / "README.md"
            self.assertEqual(
                readme.read_text(encoding="utf-8"), "# alpha\n\nreadme for alpha"
            )
            self.assertEqual(
                len(load_repositories(settings, "demo-org")), 3
            )
            repositories_txt = (
                tmp / "meta" / "demo-org" / "repositories.txt"
            ).read_text(encoding="utf-8")
            self.assertEqual(
                repositories_txt.splitlines(), ["alpha", "beta", "gamma"]
            )

            # 再次抓取 alpha 时应命中已有文件，不再请求 GitHub。
            second = fetch_repositories(
                settings,
                "demo-org",
                repo_names=["alpha"],
                client=client,
            )
            self.assertEqual(second.skipped, 1)
            self.assertEqual(second.downloaded, 0)
            self.assertEqual(client.readme_calls, ["alpha", "beta"])


if __name__ == "__main__":
    unittest.main()
