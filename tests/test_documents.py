import unittest

from personal_kb.config import Settings
from personal_kb.documents import (
    load_knowledge_chunks,
    load_knowledge_documents,
    load_repository_lookup,
)
from personal_kb.utils import atomic_write_json
from tests._support import project_tmp


class DocumentTests(unittest.TestCase):
    def test_load_documents_chunks_and_repo_metadata(self):
        with project_tmp() as data_dir:
            settings = Settings(
                data_dir=data_dir, chunk_size=40, chunk_overlap=5
            )
            knowledge_dir = data_dir / "knowledge"
            summary_dir = knowledge_dir / "readme_summary" / "demo"
            summary_dir.mkdir(parents=True)
            (summary_dir / "pumpkin.md").write_text(
                "# pumpkin\n\n"
                + "南瓜书是对西瓜书公式的详细推导。" * 4,
                encoding="utf-8",
            )
            (knowledge_dir / "ignored.csv").write_text(
                "a,b", encoding="utf-8"
            )
            (knowledge_dir / ".hidden.md").write_text(
                "hidden", encoding="utf-8"
            )
            atomic_write_json(
                data_dir / "meta" / "demo" / "repositories.json",
                {
                    "org": "demo",
                    "repositories": [
                        {
                            "name": "pumpkin",
                            "html_url": "https://github.com/demo/pumpkin",
                        }
                    ],
                },
            )

            lookup = load_repository_lookup(settings)
            self.assertEqual(
                lookup[("demo", "pumpkin")]["url"],
                "https://github.com/demo/pumpkin",
            )

            documents = load_knowledge_documents(settings)
            self.assertEqual(
                [document.source for document in documents],
                ["readme_summary/demo/pumpkin.md"],
            )
            self.assertEqual(documents[0].metadata["repo"], "pumpkin")
            self.assertEqual(
                documents[0].metadata["url"],
                "https://github.com/demo/pumpkin",
            )

            _, chunks = load_knowledge_chunks(settings)
            self.assertGreater(len(chunks), 1)
            self.assertEqual(len({chunk.id for chunk in chunks}), len(chunks))
            self.assertTrue(
                all(chunk.metadata["repo"] == "pumpkin" for chunk in chunks)
            )
            self.assertTrue(all(len(chunk.text) <= 40 for chunk in chunks))
            self.assertEqual(
                [chunk.metadata["chunk_index"] for chunk in chunks],
                list(range(len(chunks))),
            )

            _, chunks_again = load_knowledge_chunks(settings)
            self.assertEqual(
                [chunk.id for chunk in chunks],
                [chunk.id for chunk in chunks_again],
            )

    def test_pdf_loading_with_pymupdf(self):
        try:
            import pymupdf
        except ImportError:
            self.skipTest("pymupdf 未安装")
        with project_tmp() as data_dir:
            knowledge_dir = data_dir / "knowledge"
            knowledge_dir.mkdir(parents=True)
            document = pymupdf.open()
            try:
                page = document.new_page()
                page.insert_text((72, 72), "Hello PDF knowledge", fontsize=12)
                document.save(str(knowledge_dir / "demo.pdf"))
            finally:
                document.close()
            settings = Settings(data_dir=data_dir)
            documents = load_knowledge_documents(settings)
            pdf_documents = [
                item for item in documents if item.source == "demo.pdf"
            ]
            self.assertEqual(len(pdf_documents), 1)
            self.assertIn("Hello PDF", pdf_documents[0].text)


if __name__ == "__main__":
    unittest.main()
