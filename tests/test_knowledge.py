"""知识库加载测试。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bot.knowledge import KnowledgeBase, parse_faq
from bot.settings import KnowledgeCfg


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        (self.dir / "a.md").write_text(
            "# 发货\n15点前的订单当天出库。\n\n## 常见问题\nQ: 包邮吗？\nA: 满 99 元包邮。\n",
            encoding="utf-8",
        )
        (self.dir / "b.csv").write_text(
            "问题,答案\n能退货吗,签收后 7 天内可以\n", encoding="utf-8"
        )
        self.cfg = KnowledgeCfg(dirs=[str(self.dir)])
        self.kb = KnowledgeBase.load([self.dir], self.cfg)

    def tearDown(self):
        self._tmp.cleanup()

    def test_files_loaded(self):
        self.assertEqual(len(self.kb.files), 2)
        self.assertEqual([f.error for f in self.kb.files if f.error], [])

    def test_chunks_created(self):
        self.assertGreaterEqual(len(self.kb.chunks), 3)

    def test_heading_in_chunk(self):
        texts = "\n".join(c.text for c in self.kb.chunks)
        self.assertIn("发货", texts)
        self.assertIn("15点前的订单当天出库", texts)

    def test_faq_parsed(self):
        faqs = self.kb.faq_chunks
        self.assertTrue(faqs)
        answers = " ".join(f.answer for f in faqs)
        self.assertIn("99", answers)

    def test_csv_row_readable(self):
        texts = "\n".join(c.text for c in self.kb.chunks)
        self.assertIn("能退货吗", texts)
        self.assertIn("7 天", texts)

    def test_stats(self):
        stats = self.kb.stats()
        self.assertEqual(stats["files"], 2)
        self.assertGreater(stats["chunks"], 0)

    def test_empty_dir_is_empty_kb(self):
        with tempfile.TemporaryDirectory() as empty:
            kb = KnowledgeBase.load([Path(empty)], self.cfg)
        self.assertEqual(kb.chunks, [])
        self.assertEqual(kb.signature, ())

    def test_signature_changes_after_edit(self):
        old = self.kb.signature
        (self.dir / "a.md").write_text("# 新标题\n新内容\n", encoding="utf-8")
        new = KnowledgeBase.load([self.dir], self.cfg)
        self.assertNotEqual(old, new.signature)

    def test_duplicate_detection(self):
        """同一份内容放两份（如 docx + 导出的 md）要能被发现。"""
        content = "# 价格\n折叠收纳箱 59 元。\n"
        (self.dir / "dup1.md").write_text(content, encoding="utf-8")
        (self.dir / "dup2.md").write_text(content, encoding="utf-8")
        kb = KnowledgeBase.load([self.dir], self.cfg)
        self.assertGreater(kb.duplicates, 0)

    def test_no_duplicates_in_normal_case(self):
        self.assertEqual(self.kb.duplicates, 0)


class FaqParseTests(unittest.TestCase):
    def test_cn_colon(self):
        pairs = parse_faq("问：包邮吗？\n答：满99包邮。")
        self.assertEqual(pairs, [("包邮吗？", "满99包邮。")])

    def test_multiline_answer(self):
        pairs = parse_faq("Q: 怎么退\nA: 联系客服\n然后寄回\n")
        self.assertEqual(len(pairs), 1)
        self.assertIn("然后寄回", pairs[0][1])

    def test_multiple_pairs(self):
        pairs = parse_faq("Q: 一\nA: 甲\n\nQ: 二\nA: 乙\n")
        self.assertEqual(len(pairs), 2)

    def test_answer_before_question_ignored(self):
        self.assertEqual(parse_faq("随便写写\nA: 没有问句\n"), [])


if __name__ == "__main__":
    unittest.main()
