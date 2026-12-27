"""Markdown 清洗与摘要输出整理。"""

from __future__ import annotations

import re

import markdown
from bs4 import BeautifulSoup

_FRONT_MATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)

# 只删除明确的推广/打卡话术，不删除“关注/链接/引用/版权”等可能承载正文的词。
_BOILERPLATE_PATTERNS = (
    "扫描下方二维码关注公众号",
    "扫描二维码关注公众号",
    "关注公众号",
    "点击关注",
    "回复关键词",
    "提取码",
    "组队打卡",
    "任务打卡",
    "组队学习的那些事",
    "组队学习",
)

_BLOCK_TAGS = (
    "p",
    "div",
    "li",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "pre",
    "blockquote",
    "section",
    "article",
    "tr",
)


def markdown_to_text(
    md_content: str,
    *,
    remove_urls: bool = True,
    filter_boilerplate: bool = True,
) -> str:
    """把 Markdown 转为适合送给模型的纯文本。

    - 去掉 YAML front matter、HTML 注释、图片徽章等不可见内容；
    - 保留正文中的链接文字，可按需删除裸 URL；
    - 只过滤明确的推广话术，避免把“版权/致谢/引用”等正文词误删。
    """
    text = (md_content or "").lstrip("\ufeff")
    if not text.strip():
        return ""
    text = _FRONT_MATTER_RE.sub("", text, count=1)
    text = _HTML_COMMENT_RE.sub(" ", text)

    html = markdown.markdown(text, extensions=["tables", "fenced_code"])
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup.find_all("br"):
        tag.replace_with("\n")
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.append("\n")
    for tag in soup.find_all(["td", "th"]):
        tag.append(" ")

    plain = soup.get_text()
    if remove_urls:
        plain = _URL_RE.sub("", plain)
    if filter_boilerplate:
        for pattern in _BOILERPLATE_PATTERNS:
            plain = plain.replace(pattern, "")

    plain = plain.replace("\r\n", "\n").replace("\r", "\n")
    plain = re.sub(r"[ \t]+", " ", plain)
    plain = re.sub(r" *\n *", "\n", plain)
    plain = re.sub(r"\n{3,}", "\n\n", plain)
    return plain.strip()


def truncate_for_prompt(text: str, max_chars: int) -> str:
    """截断到固定字符数，并尽量停在换行处。"""
    if max_chars <= 0:
        raise ValueError("max_chars 必须大于 0")
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    head = text[:max_chars].rstrip()
    newline = head.rfind("\n")
    if newline >= int(max_chars * 0.8):
        head = head[:newline].rstrip()
    return head + "\n……（后续内容因长度限制已截断）"


def clean_summary_output(text: str) -> str:
    """去掉模型偶尔包裹的代码围栏和开头的一级标题。"""
    result = (text or "").strip()
    if result.startswith("```"):
        lines = result.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        result = "\n".join(lines).strip()
    result = re.sub(r"^#{1,6}\s*", "", result)
    return result.strip()
