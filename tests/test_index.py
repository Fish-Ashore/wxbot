"""BM25 索引与检索层测试。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bot.index import BM25Index
from bot.knowledge import Chunk, KnowledgeBase
from bot.retriever import Retriever
from bot.settings import KnowledgeCfg, RetrievalCfg

CHUNKS = [
    Chunk(cid=0, text="退货政策 7天无理由退货，质量问题包邮。", source="a.md", heading="退货"),
    Chunk(cid=1, text="发货时间 15点前当天出库，满99包邮。", source="a.md", heading="发货"),
    Chunk(cid=2, text="发票 支持电子普通发票，需要税号。", source="a.md", heading="发票"),
]


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index().build(CHUNKS)

    def test_search_returns_best(self):
        hits = self.index.search("怎么退货", top_k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.cid, 0)

    def test_search_empty_query(self):
        self.assertEqual(self.index.search(""), [])

    def test_unrelated_query_scores_low(self):
        hits = self.index.search("今天天气怎么样", top_k=3)
        self.assertFalse(hits)

    def test_stats(self):
        stats = self.index.stats()
        self.assertEqual(stats["chunks"], 3)
        self.assertGreater(stats["terms"], 0)

    def test_coverage_high_for_matching_terms(self):
        self.assertGreaterEqual(self.index.coverage("退货", 0), 0.9)

    def test_coverage_low_for_unknown_terms(self):
        self.assertLess(self.index.coverage("天气", 0), 0.1)

    def test_coverage_penalizes_unknown_terms(self):
        """问句里混入知识库没有的词，覆盖率要下降。"""
        self.assertGreater(self.index.coverage("退货", 0), self.index.coverage("退货天气", 0))


class RetrieverTests(unittest.TestCase):
    def _build(self, synonyms=None, min_score=0.0, faq_threshold=0.8, top_k=3):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "kb.md").write_text(
                "# 退货\n7天无理由退货。\n\nQ: 包邮吗？\nA: 满99元包邮。\n",
                encoding="utf-8",
            )
            kb = KnowledgeBase.load([d], KnowledgeCfg(dirs=[str(d)]))
        cfg = RetrievalCfg(
            top_k=top_k,
            min_score=min_score,
            faq_threshold=faq_threshold,
            synonyms=synonyms or {"退款": ["退货"]},
        )
        return Retriever(kb, cfg)

    def test_faq_direct_match(self):
        retriever = self._build()
        result = retriever.retrieve("包邮吗？")
        self.assertIsNotNone(result.faq)
        self.assertIn("99", result.faq.answer)

    def test_faq_no_match_for_other_question(self):
        retriever = self._build()
        result = retriever.retrieve("支持开发票吗")
        self.assertIsNone(result.faq)

    def test_synonym_expansion(self):
        retriever = self._build()
        result = retriever.retrieve("能退款吗")
        self.assertTrue(result.hits)
        self.assertIn("退货", result.hits[0].chunk.text)

    def test_relevance_threshold(self):
        retriever = self._build(min_score=999)
        result = retriever.retrieve("能退款吗")
        self.assertFalse(retriever.is_relevant(result))

    def test_build_context_contains_source(self):
        retriever = self._build()
        result = retriever.retrieve("退货怎么弄")
        context = retriever.build_context(result)
        self.assertIn("kb.md", context)


if __name__ == "__main__":
    unittest.main()
