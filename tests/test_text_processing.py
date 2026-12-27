import unittest

from personal_kb.text_processing import (
    clean_summary_output,
    markdown_to_text,
    truncate_for_prompt,
)


class TextProcessingTests(unittest.TestCase):
    def test_markdown_to_text_keeps_inline_words_and_removes_urls(self):
        raw = """---
title: demo
---
# 标题

Hello **world** and [link](https://example.com).

![badge](https://img.shields.io/badge.svg)

扫描下方二维码关注公众号
真正的正文 https://example.com/path
"""
        text = markdown_to_text(raw)
        self.assertIn("Hello world", text)
        self.assertIn("link", text)
        self.assertIn("标题", text)
        self.assertIn("真正的正文", text)
        self.assertNotIn("https://", text)
        self.assertNotIn("扫描下方二维码关注公众号", text)
        self.assertNotIn("title: demo", text)

    def test_filters_can_be_disabled(self):
        text = markdown_to_text(
            "关注公众号 https://example.com/path",
            remove_urls=False,
            filter_boilerplate=False,
        )
        self.assertIn("关注公众号", text)
        self.assertIn("https://example.com/path", text)

    def test_truncate_for_prompt(self):
        text = "a" * 50
        result = truncate_for_prompt(text, 20)
        self.assertTrue(result.startswith("a" * 20))
        self.assertIn("截断", result)
        with self.assertRaises(ValueError):
            truncate_for_prompt(text, 0)
        self.assertEqual(truncate_for_prompt("short", 20), "short")

    def test_clean_summary_output(self):
        result = clean_summary_output("```markdown\n# 标题\n\n摘要正文\n```")
        self.assertEqual(result, "标题\n\n摘要正文")


if __name__ == "__main__":
    unittest.main()
