"""检索层：同义词扩展 + BM25 + FAQ 近似命中 + 上下文拼装。"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .index import BM25Index, Hit
from .knowledge import Chunk, KnowledgeBase
from .settings import RetrievalCfg
from .textutil import keywords_of, normalize, squeeze, tokenize

log = logging.getLogger(__name__)

# 比较 FAQ 时忽略标点，避免「包邮吗」和「包邮吗？」被判成两个问题
_PUNCT_RE = re.compile(
    r"[\s，。？！、；：,.?!;:（）()\[\]【】<>《》\"'“”‘’…～~·\-—_/\\|]+"
)


def _squash(text: str) -> str:
    """只保留文字和数字，用于字面相似度比较。"""
    return _PUNCT_RE.sub("", normalize(text))


@dataclass
class RetrievalResult:
    """一次检索的完整结果。"""

    question: str
    hits: List[Hit] = field(default_factory=list)
    faq: Optional[Chunk] = None
    faq_score: float = 0.0
    best_score: float = 0.0
    coverage: float = 0.0

    @property
    def has_context(self) -> bool:
        return self.best_score >= 0 and bool(self.hits)

    def summary(self) -> str:
        parts = [f"命中 {len(self.hits)} 条"]
        if self.faq:
            parts.append(f"FAQ 直答({self.faq_score:.2f})")
        if self.hits:
            parts.append(f"最高分 {self.hits[0].score:.2f}")
            parts.append(f"覆盖率 {self.coverage:.2f}")
        return "，".join(parts)


class Retriever:
    """把知识库包装成「问题 → 上下文」的检索器。"""

    def __init__(self, kb: KnowledgeBase, cfg: RetrievalCfg):
        self.cfg = cfg
        self.index = BM25Index().build(kb.chunks)
        self.faqs: List[Chunk] = kb.faq_chunks
        self._synonym_map: Dict[str, List[str]] = {
            normalize(k): [normalize(v) for v in vals]
            for k, vals in (cfg.synonyms or {}).items()
        }

    # -- 同义词 -----------------------------------------------------------

    def _expand(self, question: str) -> List[str]:
        """把问题里出现的同义词/别名，扩展成额外检索词。"""
        if not self._synonym_map:
            return []
        norm = normalize(question)
        extra: List[str] = []
        for key, values in self._synonym_map.items():
            if key and key in norm:
                for value in values:
                    extra.extend(keywords_of(value))
            else:
                for value in values:
                    if value and value in norm:
                        extra.extend(keywords_of(key))
        return extra

    # -- 检索 -------------------------------------------------------------

    def retrieve(self, question: str) -> RetrievalResult:
        question = squeeze(question)
        result = RetrievalResult(question=question)
        if not question:
            return result

        faq, faq_score = self.match_faq(question)
        result.faq = faq
        result.faq_score = faq_score

        extra = self._expand(question)
        hits = self.index.search(
            question,
            top_k=max(self.cfg.top_k * 2, self.cfg.top_k + 2),
            extra_terms=extra,
        )
        # 同一条内容可能既是 FAQ 又是正文，按文本去重
        seen: Set[str] = set()
        kept: List[Hit] = []
        for hit in hits:
            key = normalize(hit.chunk.text)
            if key in seen:
                continue
            seen.add(key)
            kept.append(hit)
        result.hits = kept[: self.cfg.top_k]
        if kept:
            result.best_score = kept[0].score
            result.coverage = self.index.coverage(question, kept[0].doc_idx, extra)
        return result

    def match_faq(self, question: str) -> Tuple[Optional[Chunk], float]:
        """在 FAQ 里找最接近的问题（字面相似度 + token 重合度）。"""
        if not self.faqs:
            return None, 0.0
        q_norm = _squash(question)
        q_tokens = set(tokenize(question))
        if not q_norm and not q_tokens:
            return None, 0.0

        best: Optional[Chunk] = None
        best_score = 0.0
        for chunk in self.faqs:
            ref = _squash(chunk.question)
            if not ref:
                continue
            ratio = SequenceMatcher(None, q_norm, ref).ratio()
            r_tokens = set(tokenize(chunk.question))
            if q_tokens and r_tokens:
                jaccard = len(q_tokens & r_tokens) / len(q_tokens | r_tokens)
                # 问题很短时字面相似度更容易误判，取两者较大值
                score = max(ratio, jaccard)
            else:
                score = ratio
            if score > best_score:
                best, best_score = chunk, score
        if best is not None and best_score >= self.cfg.faq_threshold:
            return best, round(best_score, 4)
        return None, round(best_score, 4)

    def is_relevant(self, result: RetrievalResult) -> bool:
        """是否有足够依据回答（FAQ 直答，或 BM25 + 覆盖率都过线）。"""
        if result.faq is not None:
            return True
        if result.best_score < self.cfg.min_score:
            return False
        return result.coverage >= self.cfg.min_coverage

    # -- 上下文 -----------------------------------------------------------

    def build_context(self, result: RetrievalResult, max_chars: int = 2400) -> str:
        """把命中片段拼成给模型的参考材料。"""
        if not result.hits:
            return ""
        blocks: List[str] = []
        used = 0
        for i, hit in enumerate(result.hits, 1):
            text = hit.chunk.text.strip()
            if not text:
                continue
            block = f"[{i}] {hit.chunk.label}\n{text}"
            if used + len(block) > max_chars and blocks:
                break
            blocks.append(block)
            used += len(block)
        return "\n\n".join(blocks)
