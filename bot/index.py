"""BM25 倒排索引（纯 Python，无需向量库/嵌入接口）。"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from .knowledge import Chunk
from .textutil import keywords_of, strip_query_noise, tokenize


@dataclass
class Hit:
    """一条检索结果。"""

    chunk: Chunk
    score: float
    doc_idx: int = -1

    def __repr__(self) -> str:
        return f"<Hit {self.score:.2f} {self.chunk.source} {self.chunk.text[:20]!r}>"


class BM25Index:
    """经典 BM25（k1=1.5, b=0.75），带倒排表加速。

    中文靠 bigram + jieba 词切分，所以「退货政策」和「退货的政策」也能对上。
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks: List[Chunk] = []
        self._postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self._doc_len: List[int] = []
        self._doc_terms: List[Set[str]] = []
        self._doc_words: List[Set[str]] = []
        self._avgdl: float = 0.0
        self._n: int = 0

    # -- 构建 -------------------------------------------------------------

    def build(self, chunks: Sequence[Chunk]) -> "BM25Index":
        self.chunks = list(chunks)
        self._postings = defaultdict(list)
        self._doc_len = []
        self._doc_terms = []
        self._doc_words = []
        df: Counter = Counter()

        for idx, chunk in enumerate(self.chunks):
            tokens = tokenize(chunk.text)
            counts = Counter(tokens)
            self._doc_len.append(len(tokens))
            self._doc_terms.append(set(counts))
            self._doc_words.append(set(keywords_of(chunk.text)))
            for term, tf in counts.items():
                self._postings[term].append((idx, tf))
                df[term] += 1

        self._n = len(self.chunks)
        self._avgdl = (sum(self._doc_len) / self._n) if self._n else 0.0
        # 预计算 IDF，搜索时直接查表
        self._idf: Dict[str, float] = {
            term: math.log(1 + (self._n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        return self

    # -- 查询 -------------------------------------------------------------

    def search(self, query: str, top_k: int = 5,
               extra_terms: Iterable[str] = ()) -> List[Hit]:
        """查询并返回 top_k 条命中（按分数降序）。"""
        if not self._n:
            return []
        tokens = tokenize(strip_query_noise(query))
        tokens.extend(extra_terms)
        if not tokens:
            return []

        scores: Dict[int, float] = defaultdict(float)
        k1, b, avgdl = self.k1, self.b, self._avgdl or 1.0
        for term in tokens:
            posting = self._postings.get(term)
            if not posting:
                continue
            idf = self._idf.get(term, 0.0)
            for doc_idx, tf in posting:
                dl = self._doc_len[doc_idx] or 1
                denom = tf + k1 * (1 - b + b * dl / avgdl)
                scores[doc_idx] += idf * tf * (k1 + 1) / denom

        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:max(1, top_k)]
        return [Hit(chunk=self.chunks[idx], score=round(score, 4), doc_idx=idx)
                for idx, score in ranked]

    def coverage(self, query: str, doc_idx: int,
                 extra_terms: Iterable[str] = ()) -> float:
        """查询词在某个片段里的 IDF 加权覆盖率（0~1）。

        BM25 分数容易被「什么」「怎么」这类高频词抬高，覆盖率看的是
        「客户问的关键词，这个片段到底盖住了多少」，用来把跑题的问题挡掉。
        """
        if not self._n or doc_idx < 0 or doc_idx >= self._n:
            return 0.0
        terms: Set[str] = set(keywords_of(query))
        terms.update(extra_terms)
        if not terms:
            return 0.0
        doc_terms = self._doc_words[doc_idx]
        # 知识库里从没出现过的词按「最高权重」计入分母：客户问的词不认识，
        # 说明这段资料大概答不了，覆盖率要因此被拉低
        unknown_idf = math.log(1 + (self._n + 0.5) / 0.5)
        total = 0.0
        matched = 0.0
        for term in terms:
            weight = self._idf.get(term, unknown_idf)
            total += weight
            if term in doc_terms:
                matched += weight
        return round(matched / total, 4) if total > 0 else 0.0

    # -- 统计 -------------------------------------------------------------

    @property
    def size(self) -> int:
        return self._n

    @property
    def terms(self) -> int:
        return len(self._postings)

    def stats(self) -> Dict[str, object]:
        return {"chunks": self._n, "terms": len(self._postings), "avgdl": round(self._avgdl, 1)}
