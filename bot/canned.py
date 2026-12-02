"""固定应答：写在 replies.toml 里的简单问答，命中就直接回复。

适用场景：在吗 / 营业时间 / 地址 / 怎么联系人工 / 谢谢 这类答案固定、
不该花模型 token、也不该被检索阈值影响的问候与常识问题。

匹配优先级按文件里的顺序，第一条命中即返回；三种写法：
    exact    完全相等（忽略大小写、标点、空格）
    keywords 包含任意一个关键词
    pattern  正则（对归一化后的文本匹配，忽略大小写）
"""
from __future__ import annotations

import logging
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

from .textutil import normalize

log = logging.getLogger(__name__)

_PUNCT = re.compile(
    r"[\s，。？！、；：,.?!;:（）()\[\]【】<>《》\"'“”‘’…～~·\-—_/\\|]+"
)


def _flat(text: str) -> str:
    """归一化后去掉标点和空白，用于宽松比较。"""
    return _PUNCT.sub("", normalize(text))


@dataclass
class CannedRule:
    """一条固定应答规则。"""

    answer: str
    exact: Sequence[str] = field(default_factory=tuple)
    keywords: Sequence[str] = field(default_factory=tuple)
    pattern: Optional[re.Pattern] = None
    pattern_text: str = ""
    max_length: int = 0
    name: str = ""

    def __post_init__(self) -> None:
        self.exact = tuple(x for x in (self.exact or ()) if x)
        self.keywords = tuple(x for x in (self.keywords or ()) if x)
        if not self.name:
            self.name = (self.answer or "")[:12]

    def matches(self, text: str) -> bool:
        flat = _flat(text)
        if not flat:
            return False
        if self.max_length and len(flat) > self.max_length:
            return False
        for phrase in self.exact:
            if flat == _flat(phrase):
                return True
        for word in self.keywords:
            if _flat(word) and _flat(word) in flat:
                return True
        if self.pattern is not None:
            try:
                return bool(self.pattern.search(flat))
            except Exception:
                return False
        return False

    def render(self, name: str = "") -> str:
        try:
            return self.answer.format(name=name or "客服助手")
        except (KeyError, IndexError):
            return self.answer

    def describe(self) -> str:
        bits = []
        if self.exact:
            bits.append("精确=" + "/".join(self.exact))
        if self.keywords:
            bits.append("包含=" + "/".join(self.keywords))
        if self.pattern_text:
            bits.append("正则=" + self.pattern_text)
        if self.max_length:
            bits.append(f"≤{self.max_length}字")
        return "，".join(bits) or "（无匹配条件）"


class CannedReplies:
    """固定应答表。"""

    def __init__(self, rules: Optional[List[CannedRule]] = None, mtime: float = 0.0):
        self.rules: List[CannedRule] = rules or []
        self.mtime = mtime

    def __len__(self) -> int:
        return len(self.rules)

    def __bool__(self) -> bool:
        return bool(self.rules)

    @classmethod
    def load(cls, path: Path, logger: Optional[logging.Logger] = None) -> "CannedReplies":
        logger = logger or log
        path = Path(path)
        if not path.is_file():
            return cls([])
        try:
            with path.open("rb") as f:
                data = tomllib.load(f)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            logger.warning("固定应答文件读取失败（%s）：%s", path, exc)
            return cls([])

        rules: List[CannedRule] = []
        for i, item in enumerate(data.get("reply", []) or [], 1):
            if not isinstance(item, dict):
                continue
            answer = str(item.get("answer") or "").strip()
            if not answer:
                logger.warning("第 %d 条固定应答没有 answer，已跳过", i)
                continue
            pattern_text = str(item.get("pattern") or "").strip()
            pattern = None
            if pattern_text:
                try:
                    pattern = re.compile(pattern_text, re.IGNORECASE)
                except re.error as exc:
                    logger.warning("第 %d 条固定应答正则写错了（%s）：%s", i, pattern_text, exc)
                    continue
            rule = CannedRule(
                answer=answer,
                exact=tuple(item.get("exact") or ()),
                keywords=tuple(item.get("keywords") or ()),
                pattern=pattern,
                pattern_text=pattern_text,
                max_length=int(item.get("max_length") or 0),
                name=str(item.get("name") or ""),
            )
            if not (rule.exact or rule.keywords or rule.pattern):
                logger.warning("第 %d 条固定应答没有任何匹配条件，已跳过", i)
                continue
            rules.append(rule)

        mtime = path.stat().st_mtime if path.exists() else 0.0
        return cls(rules, mtime)

    def match(self, text: str) -> Optional[CannedRule]:
        """按顺序返回第一条命中的规则。"""
        if not text:
            return None
        for rule in self.rules:
            if rule.matches(text):
                return rule
        return None
