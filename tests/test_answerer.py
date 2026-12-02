"""回答引擎测试（不连微信、不连真实模型）。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bot.answerer import Answerer, sanitize
from bot.llm import LLMError
from bot.settings import (
    BotCfg,
    KnowledgeCfg,
    LLMCfg,
    LogCfg,
    RetrievalCfg,
    SendCfg,
    Settings,
    WeChatCfg,
)


class FakeLLM:
    def __init__(self, text: str = "好的，我来帮您处理。", error: bool = False):
        self.text = text
        self.error = error
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append(messages)
        if self.error:
            raise LLMError("模拟网络错误")
        return self.text

    def describe(self):
        return "fake"


def make_settings(kb_dir: Path, min_score: float = 0.0, faq_threshold: float = 0.8,
                  min_coverage: float = 0.0) -> Settings:
    return Settings(
        root=kb_dir,
        bot=BotCfg(name="小助手"),
        wechat=WeChatCfg(),
        send=SendCfg(),
        retrieval=RetrievalCfg(top_k=3, min_score=min_score,
                               min_coverage=min_coverage, faq_threshold=faq_threshold),
        llm=LLMCfg(api_key="test-key"),
        knowledge=KnowledgeCfg(dirs=[str(kb_dir)]),
        logging=LogCfg(),
    )


class AnswererTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        (self.dir / "kb.md").write_text(
            "# 退货\n支持 7 天无理由退货，质量问题来回运费由店铺承担。\n\n"
            "# 发货\n15 点前付款当天出库。\n\n"
            "# 价格\n折叠收纳箱 59 元，三层置物架 129 元，满 99 元包邮。\n\n"
            "Q: 包邮吗？\nA: 满 99 元包邮，不满 99 元运费 8 元。\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _answerer(self, **kwargs) -> Answerer:
        settings = make_settings(self.dir, **kwargs)
        answerer = Answerer(settings)
        answerer.load()
        answerer.llm = FakeLLM()
        return answerer

    def test_small_talk_shortcut(self):
        answer = self._answerer().answer("你好")
        self.assertEqual(answer.kind, "smalltalk")
        self.assertIn("小助手", answer.text)

    def test_thanks_reply(self):
        answer = self._answerer().answer("谢谢")
        self.assertEqual(answer.kind, "smalltalk")
        self.assertIn("不客气", answer.text)

    def test_capability_question(self):
        answer = self._answerer().answer("你可以做什么？")
        self.assertEqual(answer.kind, "smalltalk")
        self.assertIn("小助手", answer.text)

    def test_canned_reply_skips_model(self):
        (self.dir / "replies.toml").write_text(
            '[[reply]]\nname = "打招呼"\nkeywords = ["在吗"]\nanswer = "在的，我是{name}"\n',
            encoding="utf-8",
        )
        answerer = self._answerer()
        answer = answerer.answer("在吗？")
        self.assertEqual(answer.kind, "canned")
        self.assertIn("小助手", answer.text)
        self.assertFalse(answerer.llm.calls)

    def test_canned_can_be_disabled(self):
        (self.dir / "replies.toml").write_text(
            '[[reply]]\nkeywords = ["在吗"]\nanswer = "在的"\n', encoding="utf-8"
        )
        answerer = self._answerer()
        answerer.settings.canned.enabled = False
        answerer.canned = answerer._load_canned()
        answer = answerer.answer("在吗？")
        self.assertEqual(answer.kind, "smalltalk")

    def test_price_question_hits_knowledge(self):
        answerer = self._answerer(min_coverage=0.25)
        answer = answerer.answer("你们家产品的价格是多少")
        self.assertEqual(answer.kind, "llm")
        self.assertGreater(answer.best_score, 1.0)

    def test_faq_direct_answer(self):
        answer = self._answerer(faq_threshold=0.7).answer("包邮吗")
        self.assertEqual(answer.kind, "faq")
        self.assertIn("99", answer.text)

    def test_llm_answer_uses_knowledge(self):
        answerer = self._answerer()
        answer = answerer.answer("退货的运费谁出")
        self.assertEqual(answer.kind, "llm")
        self.assertTrue(answerer.llm.calls)
        messages = answerer.llm.calls[0]
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("退货", messages[0]["content"])

    def test_history_passed_to_model(self):
        answerer = self._answerer()
        answerer.answer("退货的运费谁出", history=[("user", "我要退货"), ("assistant", "好的")])
        messages = answerer.llm.calls[0]
        roles = [m["role"] for m in messages]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])

    def test_fallback_when_not_relevant(self):
        answerer = self._answerer(min_score=999)
        answer = answerer.answer("你们老板姓什么")
        self.assertEqual(answer.kind, "fallback")
        self.assertEqual(answer.text, answerer.settings.send.fallback_reply)
        self.assertFalse(answerer.llm.calls)

    def test_coverage_gate_rejects_off_topic(self):
        """分数够、但关键词覆盖率低的问题同样走兜底。"""
        answerer = self._answerer(min_score=0.0, min_coverage=0.6)
        answer = answerer.answer("你们老板姓什么")
        self.assertEqual(answer.kind, "fallback")

    def test_error_reply_when_llm_fails(self):
        answerer = self._answerer()
        answerer.llm = FakeLLM(error=True)
        answer = answerer.answer("退货的运费谁出")
        self.assertEqual(answer.kind, "error")
        self.assertEqual(answer.text, answerer.settings.send.error_reply)

    def test_empty_question(self):
        answer = self._answerer().answer("   ")
        self.assertTrue(answer.empty)


class SanitizeTests(unittest.TestCase):
    def test_removes_internal_phrasing(self):
        self.assertEqual(sanitize("根据知识库，满99包邮。"), "满99包邮。")

    def test_removes_markdown_bold(self):
        self.assertEqual(sanitize("**满99包邮**"), "满99包邮")

    def test_removes_heading_marks(self):
        self.assertEqual(sanitize("## 发货时间\n当天出库"), "发货时间\n当天出库")

    def test_removes_bullet(self):
        self.assertEqual(sanitize("- 当天出库\n- 次日达"), "当天出库\n次日达")


if __name__ == "__main__":
    unittest.main()
