"""微信收发层测试：用假的 GUI / 回答引擎，不碰真实微信。"""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from typing import List

from bot.answerer import Answer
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
from bot.wechat_bot import ChatTarget, WeChatBot


class Resp(dict):
    """模仿 wechatauto 的 WxResponse（dict + 真值语义）。"""

    def __init__(self, ok: bool, message: str = ""):
        super().__init__(status="成功" if ok else "失败", message=message)

    def __bool__(self) -> bool:
        return self["status"] == "成功"


class FakeGUI:
    def __init__(self, results: List):
        self.results = list(results)
        self.sent: List[tuple] = []
        self.ats: List[tuple] = []
        self.opened: List[str] = []
        self.open_ok = True

    def _next(self) -> "Resp":
        item = self.results.pop(0) if self.results else True
        if isinstance(item, tuple):
            ok, message = item
        else:
            ok, message = bool(item), "" if item else "模拟失败"
        return Resp(ok, message)

    def is_alive(self) -> bool:
        return True

    def send_msg(self, text, who=None, verify=False):
        self.sent.append((text, who, verify))
        return self._next()

    def open_chat(self, name, exact=False):
        self.opened.append(name)
        return self.open_ok

    def at_member(self, member, text, who=None, verify=False):
        self.ats.append((member, text, who))
        return self._next()


class FakeAnswerer:
    def __init__(self, text: str = "满 99 元包邮。"):
        self.text = text
        self.calls: List[tuple] = []

    def answer(self, question, history=None):
        self.calls.append((question, list(history or [])))
        return Answer(text=self.text, kind="llm")


def make_settings(tmp: Path, **wechat_kwargs) -> Settings:
    wechat_kwargs.setdefault("groups", ["测试群"])
    wechat_kwargs.setdefault("trigger", "at")
    return Settings(
        root=tmp,
        bot=BotCfg(name="小助手", aliases=["客服"]),
        wechat=WeChatCfg(**wechat_kwargs),
        send=SendCfg(retries=1, cooldown=0.0, max_per_minute=100, stale_after=180,
                     confirm_timeout=0.3),
        retrieval=RetrievalCfg(),
        llm=LLMCfg(api_key="test"),
        knowledge=KnowledgeCfg(dirs=[str(tmp)]),
        logging=LogCfg(dir=str(tmp / "logs")),
    )


CHAT = ChatTarget(username="123@chatroom", name="测试群", aliases=("小助手", "fish"))


class FakeDB:
    """只实现回读确认用到的那一个方法。"""

    def __init__(self, rows=None):
        self.rows = rows or []

    def get_messages(self, user, limit=10):
        return self.rows[:limit]


def own_row(text: str, age: float = 0.0, sender: str = "wxid_me") -> dict:
    """模仿数据库里「自己发的一条消息」。"""
    return {
        "content": text,
        "sender_username": sender,
        "sender_id": 1,
        "create_time": time.time() - age,
        "type": "文本",
    }


class SendTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _bot(self, **kwargs) -> WeChatBot:
        bot = WeChatBot(make_settings(self.tmp, **kwargs), answerer=FakeAnswerer())
        bot.self_wxid = "wxid_me"
        return bot

    def test_send_confirmed_by_db(self):
        bot = self._bot()
        bot.db = FakeDB([own_row("你好")])
        bot.gui = FakeGUI([True])
        self.assertTrue(bot.send_text(CHAT, "你好"))
        self.assertEqual(bot.gui.sent[0][0], "你好")
        self.assertEqual(bot.gui.sent[0][1], "测试群")
        # 我们自己回读数据库确认，不依赖库的 verify
        self.assertFalse(bot.gui.sent[0][2])

    def test_success_without_db_row_is_not_reported_success(self):
        """库说成功但库里查不到 → 不能当成功（可能是发错会话）。"""
        bot = self._bot()
        bot.db = FakeDB([])
        bot.gui = FakeGUI([True])
        self.assertFalse(bot.send_text(CHAT, "你好"))
        self.assertEqual(len(bot.gui.sent), 1)

    def test_uncertain_result_never_resends(self):
        """已执行发送但没确认：绝不能重发，否则客户群里会出现两条一样的消息。"""
        bot = self._bot()
        bot.db = FakeDB([])
        bot.gui = FakeGUI([(False, "消息已操作发送，但数据库未确认（等了 8s）"),
                           (True, "")])
        self.assertFalse(bot.send_text(CHAT, "你好"))
        self.assertEqual(len(bot.gui.sent), 1)

    def test_retries_only_on_clear_failure(self):
        bot = self._bot()
        bot.db = FakeDB([own_row("你好")])
        bot.gui = FakeGUI([(False, "微信窗口不可见"), (True, "")])
        self.assertTrue(bot.send_text(CHAT, "你好"))
        self.assertEqual(len(bot.gui.sent), 2)

    def test_send_fails_after_retries(self):
        bot = self._bot()
        bot.db = FakeDB([])
        bot.gui = FakeGUI([(False, "微信窗口不可见")] * 3)
        self.assertFalse(bot.send_text(CHAT, "你好"))
        self.assertEqual(len(bot.gui.sent), 2)  # 1 次 + 1 次重试

    def test_send_at_back_uses_at_member(self):
        """reply_at_back 属于 [wechat] 配置，别拿错配置段（曾踩过坑）。"""
        bot = self._bot(reply_at_back=True)
        bot.db = FakeDB([own_row("你好")])
        bot.gui = FakeGUI([True])
        self.assertTrue(bot.send_text(CHAT, "你好", at_member="张三"))
        self.assertEqual(bot.gui.ats[0][0], "张三")
        self.assertFalse(bot.gui.sent)

    def test_at_back_falls_back_to_plain_message(self):
        bot = self._bot(reply_at_back=True)
        bot.db = FakeDB([own_row("你好")])
        bot.gui = FakeGUI([(False, "未在成员列表中找到：张三"), (True, "")])
        self.assertTrue(bot.send_text(CHAT, "你好", at_member="张三"))
        self.assertEqual(len(bot.gui.sent), 1)

    def test_empty_text_not_sent(self):
        bot = self._bot()
        bot.gui = FakeGUI([])
        self.assertFalse(bot.send_text(CHAT, "   "))
        self.assertEqual(bot.gui.sent, [])

    def test_aborts_when_target_chat_cannot_open(self):
        """打不开目标会话就不发，避免坐标回退把消息发进别的会话。"""
        bot = self._bot()
        bot.db = FakeDB([own_row("你好")])
        bot.gui = FakeGUI([True])
        bot.gui.open_ok = False
        self.assertFalse(bot.send_text(CHAT, "你好"))
        self.assertEqual(bot.gui.sent, [])


class HandleMessageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.bot = WeChatBot(make_settings(self.tmp), answerer=FakeAnswerer("满 99 包邮。"))
        self.bot.self_wxid = "wxid_me"
        self.bot.gui = FakeGUI([True])

    def tearDown(self):
        self._tmp.cleanup()

    def _msg(self, content="", sender="wxid_customer", mtype="文本", age=0.0, local_id=1):
        return {
            "type": mtype,
            "content": content,
            "sender_username": sender,
            "sender_id": 123,
            "create_time": time.time() - age,
            "local_id": local_id,
        }

    def test_replies_when_mentioned(self):
        sent = self.bot.handle_message(CHAT, self._msg("@小助手 包邮吗"))
        self.assertEqual(sent, "满 99 包邮。")
        self.assertEqual(self.bot.answerer.calls[0][0], "包邮吗")

    def test_ignores_without_mention(self):
        self.assertIsNone(self.bot.handle_message(CHAT, self._msg("包邮吗")))
        self.assertEqual(self.bot.answerer.calls, [])

    def test_ignores_own_message(self):
        msg = self._msg("@小助手 自问自答", sender="wxid_me")
        self.assertIsNone(self.bot.handle_message(CHAT, msg))

    def test_ignores_non_text(self):
        self.assertIsNone(self.bot.handle_message(CHAT, self._msg("@小助手 图片", mtype="图片")))

    def test_ignores_stale_message(self):
        self.assertIsNone(self.bot.handle_message(CHAT, self._msg("@小助手 昨天的", age=600)))
        self.assertEqual(self.bot.answerer.calls, [])

    def test_dedupes_same_message(self):
        msg = self._msg("@小助手 包邮吗", local_id=7)
        self.bot.handle_message(CHAT, msg)
        self.assertIsNone(self.bot.handle_message(CHAT, msg))

    def test_history_carries_previous_turn(self):
        self.bot.handle_message(CHAT, self._msg("@小助手 包邮吗", local_id=1))
        self.bot.handle_message(CHAT, self._msg("@小助手 那退货呢", local_id=2))
        history = self.bot.answerer.calls[1][1]
        self.assertEqual(history[0], ("user", "包邮吗"))
        self.assertEqual(history[1], ("assistant", "满 99 包邮。"))

    def test_send_failure_does_not_poison_history(self):
        self.bot.gui = FakeGUI([False, False, False])
        self.assertIsNone(self.bot.handle_message(CHAT, self._msg("@小助手 包邮吗")))
        self.bot.gui = FakeGUI([True])
        self.bot.handle_message(CHAT, self._msg("@小助手 包邮吗", local_id=2))
        # 失败的回复不该进历史，客户的话说了一遍就够
        history = self.bot.answerer.calls[-1][1]
        self.assertEqual(history, [])


class TriggerModeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _bot(self, **kwargs) -> WeChatBot:
        bot = WeChatBot(make_settings(self.tmp, **kwargs), answerer=FakeAnswerer("好的"))
        bot.self_wxid = "wxid_me"
        bot.gui = FakeGUI([True])
        return bot

    @staticmethod
    def _msg(content, local_id=1):
        return {
            "type": "文本",
            "content": content,
            "sender_username": "wxid_customer",
            "sender_id": 123,
            "create_time": time.time(),
            "local_id": local_id,
        }

    def test_keywords_mode_replies_on_keyword(self):
        bot = self._bot(trigger="keywords", keywords=["包邮", "退货"])
        self.assertEqual(bot.handle_message(CHAT, self._msg("你们包邮吗")), "好的")

    def test_keywords_mode_ignores_chitchat(self):
        bot = self._bot(trigger="keywords", keywords=["包邮", "退货"])
        self.assertIsNone(bot.handle_message(CHAT, self._msg("今天中午吃啥")))
        self.assertEqual(bot.answerer.calls, [])

    def test_keywords_mode_also_replies_when_mentioned(self):
        bot = self._bot(trigger="keywords", keywords=["包邮"])
        self.assertEqual(bot.handle_message(CHAT, self._msg("@小助手 在吗")), "好的")

    def test_all_mode_replies_without_mention(self):
        bot = self._bot(trigger="all")
        self.assertEqual(bot.handle_message(CHAT, self._msg("随便聊聊")), "好的")

    def test_at_mode_is_default(self):
        bot = self._bot()
        self.assertIsNone(bot.handle_message(CHAT, self._msg("你们包邮吗")))

    def test_strips_wechat_transport_prefix(self):
        """真实库里的 @ 消息带 «wxid_xxx:\\n» 前缀，不能混进问题里。"""
        bot = self._bot()
        raw = "wxid_t4wyrlcmdf6222:\n@fish\u2005你们家产品的价格是多少？"
        self.assertEqual(bot.handle_message(CHAT, self._msg(raw)), "好的")
        self.assertEqual(bot.answerer.calls[0][0], "你们家产品的价格是多少?")


if __name__ == "__main__":
    unittest.main()
