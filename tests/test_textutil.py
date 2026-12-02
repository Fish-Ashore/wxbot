"""文本处理层单元测试：python -m unittest discover -s tests -t ."""
from __future__ import annotations

import unittest

from bot.textutil import (
    clean_reply,
    detect_mention,
    normalize,
    split_long,
    strip_mention,
    strip_query_noise,
    tokenize,
)

ALIASES = ["小助手", "fish", "客服"]


class MentionTests(unittest.TestCase):
    def test_leading_mention(self):
        self.assertEqual(detect_mention("@小助手 发货要多久", ALIASES), "小助手")

    def test_ascii_mention(self):
        self.assertEqual(detect_mention("@fish 你好", ALIASES), "fish")

    def test_fullwidth_at(self):
        self.assertEqual(detect_mention("＠客服 在吗", ALIASES), "客服")

    def test_wechat_wide_space(self):
        self.assertEqual(detect_mention("@fish\u2005你好", ALIASES), "fish")

    def test_no_mention(self):
        self.assertIsNone(detect_mention("发货要多久", ALIASES))

    def test_other_mention(self):
        self.assertIsNone(detect_mention("@张三 你好", ALIASES))

    def test_mention_in_middle(self):
        self.assertEqual(detect_mention("麻烦 @小助手 看一下", ALIASES), "小助手")

    def test_strip_leading(self):
        text, hit = strip_mention("@小助手 发货要多久", ALIASES)
        self.assertEqual(hit, "小助手")
        self.assertEqual(text, "发货要多久")

    def test_strip_without_mention(self):
        text, hit = strip_mention("发货要多久", ALIASES)
        self.assertIsNone(hit)
        self.assertEqual(text, "发货要多久")

    def test_longer_alias_prefix(self):
        # 群里昵称可能比配置的名字长，前缀匹配也要能剥掉
        text, hit = strip_mention("@小助手Pro 你好", ["小助手"])
        self.assertIsNotNone(hit)
        self.assertEqual(text, "你好")

    def test_wechat_transport_prefix(self):
        """微信 4.x 群里 @ 消息落库会带 «wxid_xxx:\\n» 前缀（实测格式）。"""
        text, hit = strip_mention("wxid_t4wyrlcmdf6222:\n@fish\u2005你们家产品的价格是多少？", ["fish"])
        self.assertEqual(hit, "fish")
        self.assertEqual(text, "你们家产品的价格是多少?")
        self.assertNotIn("wxid", text)

    def test_transport_prefix_without_mention(self):
        text, hit = strip_mention("123456@chatroom: 多少钱", ["fish"])
        self.assertIsNone(hit)
        self.assertEqual(text, "多少钱")


class TokenizeTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("  ＡＢＣ　１２３ "), "abc 123")

    def test_chinese_bigram(self):
        tokens = tokenize("退货政策")
        for t in ("退货", "货政", "政策"):
            self.assertIn(t, tokens)

    def test_ascii_word(self):
        self.assertIn("iphone15", tokenize("iPhone15 多少钱"))

    def test_empty(self):
        self.assertEqual(tokenize("   "), [])


class ReplyTests(unittest.TestCase):
    def test_strip_prefix(self):
        self.assertEqual(clean_reply("答： 满99包邮"), "满99包邮")

    def test_strip_code_fence(self):
        self.assertEqual(clean_reply("```\n好的\n```"), "好的")

    def test_collapse_blank_lines(self):
        self.assertEqual(clean_reply("第一行\n\n\n\n第二行"), "第一行\n\n第二行")

    def test_truncate_max_len(self):
        self.assertTrue(clean_reply("字" * 100, max_len=20).endswith("…"))


class QueryNoiseTests(unittest.TestCase):
    def test_removes_filler(self):
        self.assertEqual(strip_query_noise("你们什么时候发货呢"), "时候发货")

    def test_keeps_content(self):
        self.assertEqual(strip_query_noise("退货运费"), "退货运费")

    def test_all_noise_falls_back_to_raw(self):
        self.assertEqual(strip_query_noise("请问"), "请问")


class SplitTests(unittest.TestCase):
    def test_short_text_kept(self):
        self.assertEqual(split_long("短文本", 100), ["短文本"])

    def test_long_text_split(self):
        text = "。".join(["这是一句测试用的话"] * 40)
        pieces = split_long(text, 100)
        self.assertGreater(len(pieces), 1)
        for piece in pieces:
            self.assertLessEqual(len(piece), 160)

    def test_overlap_keeps_context(self):
        text = "。".join([f"第{i}句测试内容" for i in range(30)])
        pieces = split_long(text, 80, overlap=10)
        self.assertGreater(len(pieces), 1)
        tail = pieces[0][-10:]
        self.assertIn(tail, pieces[1])

    def test_overlap_keeps_line_break(self):
        """重叠拼接不能把两行粘成一行（表格行会被拼坏）。"""
        text = "\n".join(["甲" * 60, "乙" * 60, "丙" * 60])
        pieces = split_long(text, 70, overlap=10)
        self.assertTrue(any("\n" in p for p in pieces[1:]))


if __name__ == "__main__":
    unittest.main()
