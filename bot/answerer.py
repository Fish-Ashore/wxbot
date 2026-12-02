"""回答引擎：知识检索 + 大模型 + 兜底策略，完全不依赖微信。

单独拆出来是为了能脱离微信测试（`python main.py sim "问题"`），
也让单元测试不需要模拟微信界面。
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

from .canned import CannedReplies
from .knowledge import KnowledgeBase
from .llm import LLMClient, LLMError
from .prompt import build_messages, capability_reply, is_small_talk
from .retriever import Retriever, RetrievalResult
from .settings import Settings
from .textutil import clean_reply

log = logging.getLogger(__name__)

# 模型偶尔会漏出这些内部说法，统一抹掉
_INTERNAL_PHRASES = re.compile(
    r"(根据(知识库|资料|文档|参考资料)[，,：:]?|从(知识库|资料)来看[，,]?|"
    r"知识库里(说|写)[，,]?|参考资料(显示|表明)[，,]?)"
)

Role = Tuple[str, str]  # (user|assistant, text)


@dataclass
class Answer:
    """一条待发送的回复。"""

    text: str
    kind: str = "llm"            # faq | llm | smalltalk | fallback | error
    hits: list = field(default_factory=list)
    faq_score: float = 0.0
    best_score: float = 0.0
    coverage: float = 0.0
    latency: float = 0.0
    error: str = ""

    @property
    def empty(self) -> bool:
        return not self.text.strip()


class Answerer:
    """把「客户问题」变成「客服回复」。"""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.kb = KnowledgeBase()
        self.retriever: Optional[Retriever] = None
        self.llm = LLMClient(settings.llm)
        self.canned = CannedReplies([])

    # -- 知识库 -----------------------------------------------------------

    def load(self) -> KnowledgeBase:
        self.kb = KnowledgeBase.load(
            self.settings.knowledge_dirs, self.settings.knowledge, logger=log
        )
        self.retriever = Retriever(self.kb, self.settings.retrieval)
        self.canned = self._load_canned()
        stats = self.kb.stats()
        log.info(
            "知识库就绪：%s 个文件 / %s 个片段（FAQ %s 条）/ 索引词 %s 个；固定应答 %d 条",
            stats["files"], stats["chunks"], stats["faq"],
            self.retriever.index.terms if self.retriever else 0,
            len(self.canned),
        )
        if stats["errors"]:
            for err in stats["errors"]:
                log.warning("知识文件读取失败：%s", err)
        return self.kb

    def _load_canned(self) -> CannedReplies:
        if not self.settings.canned.enabled:
            return CannedReplies([])
        path = self.settings.canned_path
        canned = CannedReplies.load(path, logger=log)
        if not canned and path.is_file():
            log.warning("固定应答文件是空的或格式有问题：%s", path)
        return canned

    def reload_if_changed(self) -> bool:
        """知识文件 / 固定应答有变动就重建（热更新）。"""
        changed = False
        if self.settings.canned.enabled:
            path = self.settings.canned_path
            mtime = path.stat().st_mtime if path.is_file() else 0.0
            if mtime != self.canned.mtime:
                self.canned = self._load_canned()
                log.info("固定应答已热更新：%d 条", len(self.canned))
                changed = True

        kb = KnowledgeBase.load(self.settings.knowledge_dirs, self.settings.knowledge, logger=log)
        if kb.signature == self.kb.signature:
            return changed
        self.kb = kb
        self.retriever = Retriever(kb, self.settings.retrieval)
        log.info("知识库已热更新：%s 个片段", len(kb.chunks))
        return True

    # -- 主流程 -----------------------------------------------------------

    def answer(self, question: str, history: Optional[Sequence[Role]] = None) -> Answer:
        started = time.perf_counter()
        question = (question or "").strip()
        if not question:
            return Answer(text="", kind="fallback")

        # 1) 固定应答：写死的简单问题，直接回，不检索也不调模型
        rule = self.canned.match(question) if self.canned else None
        if rule is not None:
            return Answer(text=rule.render(self.settings.bot.name), kind="canned",
                          latency=time.perf_counter() - started)

        # 2) 寒暄/道谢：固定话术，不查资料也不调模型
        small = is_small_talk(question)
        if small:
            text = small.format(name=self.settings.bot.name)
            return Answer(text=text, kind="smalltalk",
                          latency=time.perf_counter() - started)

        # 1.5) 问「你能做什么」：知识库不会有，固定介绍
        meta = capability_reply(question, self.settings.bot.name)
        if meta:
            return Answer(text=meta, kind="smalltalk",
                          latency=time.perf_counter() - started)

        # 2) 检索
        result = self.retrieve(question)

        # 3) FAQ 命中：直接回答，省一次模型调用
        if result.faq is not None:
            text = clean_reply(result.faq.answer, max_len=500)
            return Answer(text=text, kind="faq", hits=result.hits,
                          faq_score=result.faq_score,
                          best_score=result.best_score,
                          coverage=result.coverage,
                          latency=time.perf_counter() - started)

        # 4) 没检索到依据：直接兜底，不编造
        if not self.retriever or not self.retriever.is_relevant(result):
            return Answer(text=self.settings.send.fallback_reply, kind="fallback",
                          hits=result.hits, best_score=result.best_score,
                          coverage=result.coverage,
                          latency=time.perf_counter() - started)

        # 5) 有依据：交给大模型组织语言
        context = self.retriever.build_context(result)
        messages = build_messages(
            question=question,
            context=context,
            name=self.settings.bot.name,
            fallback_reply=self.settings.send.fallback_reply,
            history=history,
            extra_rules=self.settings.bot.extra_rules,
        )
        try:
            raw = self.llm.chat(messages)
        except LLMError as exc:
            log.error("大模型调用失败：%s", exc)
            if self.settings.send.on_error_reply:
                return Answer(text=self.settings.send.error_reply, kind="error",
                              hits=result.hits, best_score=result.best_score,
                              latency=time.perf_counter() - started,
                              error=str(exc))
            return Answer(text="", kind="error", error=str(exc),
                          latency=time.perf_counter() - started)

        text = sanitize(raw)
        if not text:
            text = self.settings.send.fallback_reply
            kind = "fallback"
        else:
            kind = "llm"
        return Answer(text=text, kind=kind, hits=result.hits,
                      best_score=result.best_score,
                      coverage=result.coverage,
                      latency=time.perf_counter() - started)

    def retrieve(self, question: str) -> RetrievalResult:
        if not self.retriever:
            return RetrievalResult(question=question)
        return self.retriever.retrieve(question)


def sanitize(text: str) -> str:
    """清洗模型输出：去内部措辞、去 Markdown 痕迹、控制长度。"""
    out = clean_reply(text, max_len=400)
    out = _INTERNAL_PHRASES.sub("", out)
    # 群聊里不要出现「# 标题」「**加粗**」「- 列表」这类观感
    out = re.sub(r"^\s*#{1,6}\s*", "", out, flags=re.MULTILINE)
    out = out.replace("**", "").replace("__", "")
    out = re.sub(r"^\s*[-*]\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out
