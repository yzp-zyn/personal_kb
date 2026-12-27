import unittest

from personal_kb.config import Settings
from personal_kb.summarize import summarize_repositories
from personal_kb.utils import atomic_write_json, read_json
from tests._support import project_tmp


class FakeChat:
    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def chat(self, messages, *, temperature=None, max_tokens=None):
        self.calls.append(messages)
        prompt = messages[-1]["content"]
        if self.fail_on and self.fail_on in prompt:
            raise RuntimeError("mock failure")
        return "这个仓库名是 demo，内容主要是演示。"


class SummarizeTests(unittest.TestCase):
    def test_generate_summary_and_record_status(self):
        with project_tmp() as data_dir:
            settings = Settings(data_dir=data_dir, org="demo")
            meta_dir = data_dir / "meta" / "demo"
            atomic_write_json(
                meta_dir / "repositories.json",
                {
                    "org": "demo",
                    "repositories": [
                        {
                            "name": "demo",
                            "description": "A demo repo",
                            "html_url": "https://github.com/demo/demo",
                        },
                        {"name": "bad", "description": None},
                        {"name": "missing", "description": None},
                    ],
                },
            )
            raw_dir = data_dir / "raw" / "demo"
            (raw_dir / "demo").mkdir(parents=True)
            (raw_dir / "demo" / "README.md").write_text(
                "# demo\n\n这是一个演示仓库，包含 https://example.com/link "
                "和 扫描下方二维码关注公众号。",
                encoding="utf-8",
            )
            (raw_dir / "bad").mkdir(parents=True)
            (raw_dir / "bad" / "README.md").write_text(
                "# bad\n\nbad repo", encoding="utf-8"
            )

            chat = FakeChat(fail_on="仓库名：bad")
            stats = summarize_repositories(
                settings, "demo", delay=0, chat_client=chat
            )

            self.assertEqual(stats.targeted, 3)
            self.assertEqual(stats.generated, 1)
            self.assertEqual(stats.failed, 1)
            self.assertEqual(stats.missing_readme, 1)
            summary_path = (
                data_dir
                / "knowledge"
                / "readme_summary"
                / "demo"
                / "demo.md"
            )
            self.assertTrue(summary_path.exists())
            self.assertIn(
                "这个仓库名是 demo",
                summary_path.read_text(encoding="utf-8"),
            )
            prompt = chat.calls[0][-1]["content"]
            self.assertIn("A demo repo", prompt)
            self.assertNotIn("https://example.com", prompt)
            self.assertNotIn("扫描下方二维码关注公众号", prompt)

            status = read_json(meta_dir / "summary_status.json")
            self.assertEqual(status["items"]["demo"]["status"], "ok")
            self.assertEqual(status["items"]["bad"]["status"], "error")
            self.assertIn(
                "mock failure", status["items"]["bad"]["error"]
            )
            self.assertEqual(
                status["items"]["missing"]["status"], "missing_readme"
            )
            self.assertFalse(
                (
                    data_dir
                    / "knowledge"
                    / "readme_summary"
                    / "demo"
                    / "bad.md"
                ).exists()
            )

            # 第二次运行应跳过已有摘要，只重试失败项。
            chat2 = FakeChat(fail_on="仓库名：bad")
            stats2 = summarize_repositories(
                settings, "demo", delay=0, chat_client=chat2
            )
            self.assertEqual(stats2.skipped, 1)
            self.assertEqual(stats2.generated, 0)
            self.assertEqual(stats2.failed, 1)
            self.assertEqual(len(chat2.calls), 1)


if __name__ == "__main__":
    unittest.main()
