"""docx / xlsx 解析测试：标题、表格、Qn+【标准答案】、表头识别。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bot.knowledge import KnowledgeBase
from bot.settings import KnowledgeCfg

try:
    from docx import Document
    HAS_DOCX = True
except ImportError:  # pragma: no cover
    HAS_DOCX = False

try:
    from openpyxl import Workbook
    HAS_XLSX = True
except ImportError:  # pragma: no cover
    HAS_XLSX = False


@unittest.skipUnless(HAS_DOCX, "需要 python-docx")
class DocxTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        doc = Document()
        doc.add_heading("第一章 产品体系", level=1)
        doc.add_heading("1.1 产品矩阵", level=2)
        doc.add_paragraph("WPS Office 包含文字、表格、演示、PDF 四个组件。")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "产品"
        table.cell(0, 1).text = "定位"
        table.cell(1, 0).text = "WPS 365"
        table.cell(1, 1).text = "组织协同办公平台"
        doc.add_heading("1.2 知识条目", level=2)
        doc.add_heading("Q1：WPS 支持哪些操作系统？", level=3)
        doc.add_paragraph("【标准答案】支持 Windows、macOS、Linux，移动端支持 Android 与 iOS。")
        doc.add_paragraph("【关键词】系统要求、Mac、Linux、信创")
        doc.save(str(self.dir / "kb.docx"))
        self.kb = KnowledgeBase.load([self.dir], KnowledgeCfg(dirs=[str(self.dir)]))

    def tearDown(self):
        self._tmp.cleanup()

    def test_heading_sections(self):
        headings = {c.heading for c in self.kb.chunks}
        self.assertTrue(any("第一章 产品体系" in h for h in headings))
        self.assertTrue(any("1.1 产品矩阵" in h for h in headings))

    def test_table_kept_in_section(self):
        texts = "\n".join(c.text for c in self.kb.chunks)
        self.assertIn("WPS 365", texts)
        self.assertIn("组织协同办公平台", texts)

    def test_heading_faq_extracted(self):
        faqs = self.kb.faq_chunks
        self.assertEqual(len(faqs), 1)
        self.assertEqual(faqs[0].question, "WPS 支持哪些操作系统？")
        self.assertIn("macOS", faqs[0].answer)
        # 答案不应带上「【标准答案】」标签
        self.assertNotIn("【标准答案】", faqs[0].answer)

    def test_keywords_stay_in_doc_chunk(self):
        texts = "\n".join(c.text for c in self.kb.chunks if c.kind == "doc")
        self.assertIn("【关键词】", texts)
        self.assertIn("系统要求", texts)


@unittest.skipUnless(HAS_XLSX, "需要 openpyxl")
class XlsxTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        wb = Workbook()
        ws = wb.active
        ws.title = "三版详细对比"
        ws.append(["WPS 办公产品三版对比"])          # 标题行
        ws.append(["对比维度", "高级平台", "旗舰平台"])  # 真表头
        ws.append(["支持平台", "Linux", "Windows"])
        ws.append(["官方定价", "399 元/人/年", "599 元/人/年"])
        ws.append(["二、AI 能力", None, None])        # 分段标题
        ws.append(["AI 写作", "基础", "完整"])
        wb.save(str(self.dir / "kb.xlsx"))
        self.kb = KnowledgeBase.load([self.dir], KnowledgeCfg(dirs=[str(self.dir)]))

    def tearDown(self):
        self._tmp.cleanup()

    def test_header_row_detected(self):
        texts = "\n".join(c.text for c in self.kb.chunks)
        # 表头是第二行，不能把标题行当列名
        self.assertIn("对比维度: 支持平台", texts)
        self.assertIn("旗舰平台: Windows", texts)
        self.assertIn("599 元/人/年", texts)

    def test_section_rows_become_headings(self):
        headings = " ".join(c.heading for c in self.kb.chunks)
        self.assertIn("二、AI 能力", headings)

    def test_title_row_kept_as_text(self):
        texts = "\n".join(c.text for c in self.kb.chunks)
        self.assertIn("WPS 办公产品三版对比", texts)


if __name__ == "__main__":
    unittest.main()
