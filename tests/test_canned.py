"""固定应答（replies.toml）测试。"""
from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from bot.canned import CannedReplies, CannedRule


class RuleMatchTests(unittest.TestCase):
    def test_exact_ignores_punctuation_and_case(self):
        rule = CannedRule(answer="A", exact=("怎么买",))
        self.assertTrue(rule.matches("怎么买？"))
        self.assertTrue(rule.matches("  怎么买  "))
        self.assertFalse(rule.matches("我想怎么买啊"))

    def test_keywords_contains(self):
        rule = CannedRule(answer="A", keywords=("转人工", "人工"))
        self.assertTrue(rule.matches("帮我转人工"))
        self.assertFalse(rule.matches("这个多少钱"))

    def test_max_length_limits_keyword_hit(self):
        rule = CannedRule(answer="A", keywords=("人工",), max_length=6)
        self.assertTrue(rule.matches("转人工"))
        self.assertFalse(rule.matches("我要投诉你们客服上次说可以退货现在又不给退我要转人工"))

    def test_pattern(self):
        rule = CannedRule(answer="A", pattern=re.compile("^你好", re.I))
        self.assertTrue(rule.matches("你好呀"))
        self.assertFalse(rule.matches("今天你好吗"))

    def test_placeholder_render(self):
        rule = CannedRule(answer="我是{name}，在的")
        self.assertEqual(rule.render("小助手"), "我是小助手，在的")

    def test_broken_placeholder_not_crash(self):
        rule = CannedRule(answer="我是{unknown}，在的")
        self.assertEqual(rule.render("小助手"), "我是{unknown}，在的")

    def test_empty_text_no_match(self):
        self.assertFalse(CannedRule(answer="A", keywords=("在吗",)).matches("   "))


class LoadTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "replies.toml"

    def tearDown(self):
        self._tmp.cleanup()

    def test_load_and_order(self):
        self.path.write_text(
            '[[reply]]\nname = "第一个"\nkeywords = ["在吗"]\nanswer = "在的"\n\n'
            '[[reply]]\nname = "第二个"\nkeywords = ["在吗", "有人吗"]\nanswer = "第二个"\n',
            encoding="utf-8",
        )
        canned = CannedReplies.load(self.path)
        self.assertEqual(len(canned), 2)
        self.assertEqual(canned.match("在吗").answer, "在的")

    def test_skip_invalid_entries(self):
        self.path.write_text(
            '[[reply]]\nanswer = "没有匹配条件"\n\n'
            '[[reply]]\nkeywords = ["在吗"]\nanswer = ""\n\n'
            '[[reply]]\npattern = "([坏"\nanswer = "正则坏了"\n\n'
            '[[reply]]\nkeywords = ["你好"]\nanswer = "好的"\n',
            encoding="utf-8",
        )
        canned = CannedReplies.load(self.path)
        self.assertEqual(len(canned), 1)
        self.assertEqual(canned.match("你好").answer, "好的")

    def test_missing_file(self):
        canned = CannedReplies.load(Path(self._tmp.name) / "nope.toml")
        self.assertEqual(len(canned), 0)
        self.assertIsNone(canned.match("在吗"))

    def test_mtime_recorded(self):
        self.path.write_text('[[reply]]\nkeywords = ["在吗"]\nanswer = "在的"\n', encoding="utf-8")
        canned = CannedReplies.load(self.path)
        self.assertGreater(canned.mtime, 0)


if __name__ == "__main__":
    unittest.main()
