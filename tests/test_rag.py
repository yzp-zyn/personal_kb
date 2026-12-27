import unittest

from personal_kb.config import Settings
from personal_kb.rag import RagAssistant
from personal_kb.vector_store import RetrievedChunk


def make_hit(text="南瓜书是对西瓜书公式的详细推导。"):
    return RetrievedChunk(
        id="chunk-1",
        text=text,
        source="readme_summary/demo/pumpkin.md",
        repo="pumpkin",
        url="https://github.com/demo/pumpkin",
        distance=0.1,
        score=0.9,
        chunk_index=0,
    )


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.queries = []

    def search(self, query, k=None):
        self.queries.append((query, k))
        return self.hits


class FakeChat:
    def __init__(self, answer="南瓜书是公式详解。[1]"):
        self.answer = answer
        self.messages = []

    def chat(self, messages, *, temperature=None, max_tokens=None):
        self.messages.append(messages)
        return self.answer


class RagTests(unittest.TestCase):
    def test_answer_includes_context_history_and_sources(self):
        retriever = FakeRetriever([make_hit()])
        chat = FakeChat()
        assistant = RagAssistant(
            Settings(),
            retriever=retriever,
            chat_client=chat,
        )

        result = assistant.answer(
            "什么是南瓜书？",
            history=[
                {"role": "user", "content": "之前的问题"},
                {"role": "assistant", "content": "之前的回答"},
            ],
        )

        self.assertEqual(result.answer, "南瓜书是公式详解。[1]")
        self.assertEqual(len(result.sources), 1)
        self.assertEqual(retriever.queries, [("什么是南瓜书？", None)])
        messages = chat.messages[0]
        self.assertEqual(
            [message["role"] for message in messages],
            ["system", "user", "assistant", "user"],
        )
        self.assertIn("南瓜书是对西瓜书公式的详细推导", messages[-1]["content"])
        self.assertIn("什么是南瓜书", messages[-1]["content"])
        self.assertIn("pumpkin", messages[-1]["content"])

    def test_no_hits_returns_fallback_without_calling_chat(self):
        chat = FakeChat()
        assistant = RagAssistant(
            Settings(),
            retriever=FakeRetriever([]),
            chat_client=chat,
        )
        result = assistant.answer("知识库之外的问题")
        self.assertEqual(result.sources, [])
        self.assertEqual(chat.messages, [])
        self.assertIn("无法回答", result.answer)


if __name__ == "__main__":
    unittest.main()
