"""文本处理：归一化、@ 识别、中文分词、切块、回复清洗。

分词策略（不依赖 jieba 也能用）：
    英文/数字 → 按词（含内部 ._- 连接）
    中文      → 单字（长度 1 的片段）+ 二元组（bigram）
    装了 jieba → 额外补上词典分词结果，复合词（如「退货政策」）更容易命中
"""
from __future__ import annotations

import logging
import re
import unicodedata
from typing import Iterable, List, Optional, Sequence, Tuple

# 零宽字符、四分之一空格（微信 @ 后面常用 \u2005）、全角空格
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u2005\u2009\u00a0\u3000"), " ")

_ASCII_WORD = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_WS = re.compile(r"\s+")

# 微信里 @ 的写法：「@昵称 正文」「@昵称\u2005正文」「＠昵称\u2005正文」
_MENTION_HEAD = re.compile(r"^\s*[@＠]\s*([^\s@＠]{1,40})[\s:：,，]*")
_ANY_MENTION = re.compile(r"[@＠]([^\s@＠]{1,40})")

# 微信 4.x 群里 @ 消息落库时会自带一段发送人标识，实测形如：
#     "wxid_t4wyrlcmdf6222:\n@fish\u2005你们家多少钱？"
# 这段前缀必须剥掉，否则会被当成问题的一部分，把检索分数和覆盖率一起拉垮
_TRANSPORT_PREFIX = re.compile(
    r"^\s*(?:wxid_[0-9A-Za-z_\-]+|\d+@chatroom|@chatroom)\s*[:：]\s*"
)

# 回复里要清掉的前缀
_REPLY_PREFIX = re.compile(
    r"^\s*(?:答|回复|回答|客服|A|Answer)\s*[:：]\s*", re.IGNORECASE
)
_CODE_FENCE = re.compile(r"```[a-zA-Z0-9]*\n?")


_jieba = None
_jieba_checked = False


def _get_jieba():
    """惰性导入 jieba（没装就返回 None，不影响主流程）。"""
    global _jieba, _jieba_checked
    if not _jieba_checked:
        _jieba_checked = True
        try:
            import jieba  # type: ignore

            jieba.setLogLevel(logging.WARNING)
            # 预热词典，避免首次分词卡顿
            jieba.initialize()
            _jieba = jieba
        except Exception:
            _jieba = None
    return _jieba


def has_jieba() -> bool:
    return _get_jieba() is not None


def normalize(text: str) -> str:
    """全角转半角、去零宽字符、压空白、转小写。"""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.translate(_INVISIBLE)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS.sub(" ", text)
    return text.strip().lower()


def squeeze(text: str) -> str:
    """只压空白，不改大小写（用于展示和发给模型）。"""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text)).translate(_INVISIBLE)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _WS.sub(" ", text).strip()


def tokenize(text: str) -> List[str]:
    """把文本切成检索 token（英文词 + 中文单字/二元组 + jieba 词）。"""
    norm = normalize(text)
    if not norm:
        return []
    tokens: List[str] = [m.group() for m in _ASCII_WORD.finditer(norm)]

    cjk_runs = _CJK_RUN.findall(norm)
    for run in cjk_runs:
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))

    jb = _get_jieba()
    if jb is not None:
        try:
            for run in cjk_runs:
                for word in jb.lcut(run):
                    word = word.strip()
                    if len(word) >= 2 and _CJK_RUN.fullmatch(word):
                        tokens.append(word)
        except Exception:
            pass
    return tokens


def detect_mention(text: str, aliases: Sequence[str]) -> Optional[str]:
    """判断文本是否 @ 了 aliases 中的某个名字，返回命中的别名。

    兼容三种情况：
      1. 消息开头就是 @xxx（最常见）；
      2. @ 出现在句子中间；
      3. 昵称本身带空格/特殊字符（截断到第一个空白，再用前缀匹配）。
    """
    if not text:
        return None
    raw = squeeze(text)
    names = [n for n in (a.strip() for a in aliases) if n]
    if not names:
        return None
    low = raw.lower()

    head = _MENTION_HEAD.match(raw)
    candidates = []
    if head:
        candidates.append(head.group(1))
    for m in _ANY_MENTION.finditer(raw):
        candidates.append(m.group(1))

    for cand in candidates:
        cand_low = cand.lower()
        for name in names:
            name_low = name.lower()
            if cand_low == name_low:
                return name
            # 昵称被空格/标点截断：只比较前缀，且至少 2 个字
            if len(name_low) >= 2 and (
                cand_low.startswith(name_low) or name_low.startswith(cand_low)
            ):
                return name
    # 兜底：整句里出现「@名字」的字面形式
    for name in names:
        if "@" + name.lower() in low or "＠" + name.lower() in low:
            return name
    return None


def strip_mention(text: str, aliases: Sequence[str]) -> Tuple[str, Optional[str]]:
    """去掉开头的 @昵称，返回 (正文, 命中的别名)。"""
    raw = squeeze(text)
    if not raw:
        return "", None
    # 先剥掉微信自带的发送人前缀（wxid_xxx:），再做 @ 判断
    raw = _TRANSPORT_PREFIX.sub("", raw).strip()
    if not raw:
        return "", None

    hit = detect_mention(raw, aliases)
    if not hit:
        return raw, None

    head = _MENTION_HEAD.match(raw)
    if head:
        rest = raw[head.end():].strip()
        # 昵称可能被截断（"@小助手 你好" vs 别名 "小助手客服"），只要前缀匹配就整体剥掉
        return rest, hit

    # @ 在句子中间：只删掉「@别名」这一小段，保留其余内容
    for name in sorted(aliases, key=len, reverse=True):
        if not name:
            continue
        for mark in ("@", "＠"):
            raw = re.sub(re.escape(mark + name), " ", raw, flags=re.IGNORECASE)
    return raw.strip(), hit


def clean_reply(text: str, max_len: int = 500) -> str:
    """清洗模型输出：去代码块/前缀/引号，压成适合群聊的短段落。"""
    if not text:
        return ""
    out = str(text).strip()
    out = _CODE_FENCE.sub("", out).replace("```", "")
    out = _REPLY_PREFIX.sub("", out)
    out = out.strip().strip('"').strip("“”").strip("'").strip()
    # 保留必要换行，但把连续空行合并
    out = re.sub(r"\n{3,}", "\n\n", out)
    lines = [ln.rstrip() for ln in out.split("\n")]
    out = "\n".join(lines).strip()
    if max_len and len(out) > max_len:
        out = out[:max_len].rstrip() + "…"
    return out


def truncate(text: str, limit: int, suffix: str = "…") -> str:
    text = text or ""
    if limit <= 0 or len(text) <= limit:
        return text
    return text[:limit].rstrip() + suffix


def keywords_of(text: str) -> List[str]:
    """取「词」级别的关键词（jieba 可用时），用于计算覆盖率。

    bigram 适合 BM25 打分（召回高），但算覆盖率时会因为「品的」「的价」这类
    跨词碎片把分母撑大，导致正常问题被判成查不到。这里只用成词的结果。
    """
    norm = normalize(strip_query_noise(text))
    if not norm:
        return []
    words: List[str] = [m.group() for m in _ASCII_WORD.finditer(norm)]
    jb = _get_jieba()
    cjk_runs = _CJK_RUN.findall(norm)
    if jb is not None:
        for run in cjk_runs:
            try:
                for word in jb.lcut(run):
                    word = word.strip()
                    if len(word) >= 2 and _CJK_RUN.fullmatch(word):
                        words.append(word)
            except Exception:
                pass
        # jieba 没切出东西时退回 bigram，保证不空
        if not words:
            for run in cjk_runs:
                words.extend(run[i:i + 2] for i in range(len(run) - 1))
    else:
        for run in cjk_runs:
            if len(run) == 1:
                words.append(run)
            else:
                words.extend(run[i:i + 2] for i in range(len(run) - 1))
    return dedupe_keep_order(words)


def split_long(text: str, size: int, overlap: int = 0) -> List[str]:
    """把过长文本按句子/换行切成不超过 size 的片段。"""
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    # 先按段落切，再对超长段落按句号切
    blocks = [b for b in re.split(r"\n{1,}", text) if b.strip()]
    pieces: List[str] = []
    for block in blocks:
        if len(block) <= size:
            pieces.append(block.strip())
            continue
        sentences = re.split(r"(?<=[。！？；!?;])", block)
        buf = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(buf) + len(sent) <= size:
                buf += sent
            else:
                if buf:
                    pieces.append(buf)
                # 单句仍然超长 → 硬切
                while len(sent) > size:
                    pieces.append(sent[:size])
                    sent = sent[size:]
                buf = sent
        if buf:
            pieces.append(buf)

    if overlap <= 0 or len(pieces) <= 1:
        return [p for p in pieces if p]

    # 相邻片段共享 overlap 个字符，避免答案被切断；补回换行，别把两行拼成一句
    merged: List[str] = []
    for i, piece in enumerate(pieces):
        if i == 0:
            merged.append(piece)
        else:
            tail = merged[-1][-overlap:].lstrip("\n")
            merged.append((tail + "\n" + piece) if tail else piece)
    return merged


def dedupe_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


# 提问里的口水词：只影响检索权重，删掉它们能让「今天天气怎么样」这种问句
# 不至于靠「今天」「怎么样」蹭到知识片段上
_QUERY_NOISE = (
    "请问一下", "请问", "怎么样", "怎么", "什么", "多少", "能不能", "可不可以",
    "有没有", "是否", "你们", "我们", "他们", "帮我", "帮忙", "一下", "哪里",
    "在哪里", "哪儿", "多久", "这个", "那个", "这边", "那边", "现在", "谢谢",
    "麻烦", "可以", "吗", "呢", "吧", "啊", "呀", "哦", "嘛", "呗", "哈",
)


def strip_query_noise(text: str) -> str:
    """去掉问句里的口水词，只留检索真正用得上的内容词。"""
    raw = squeeze(text)
    if not raw:
        return ""
    out = raw
    for phrase in _QUERY_NOISE:
        out = out.replace(phrase, " ")
    out = _WS.sub(" ", out).strip()
    return out or raw

