"""知识库加载：把知识文件切成可检索的片段。

支持的格式：
    .md / .markdown / .txt   按标题分节，再按长度切块
    .docx                    段落 + 表格（需要 python-docx）
    .pdf                     逐页抽取文本（需要 pypdf）
    .xlsx                    每行转成「列名: 值」（需要 openpyxl）
    .csv                     同上（标准库）

FAQ 约定：文本里出现「Q: 问题 / A: 答案」（也认「问：/ 答：」）会被解析成
问答对，客户问到相似问题时可直达答案，不必调用大模型。
"""
from __future__ import annotations

import csv
import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .settings import KnowledgeCfg
from .textutil import split_long

log = logging.getLogger(__name__)

TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
DOCX_SUFFIXES = {".docx"}
PDF_SUFFIXES = {".pdf"}
SHEET_SUFFIXES = {".xlsx", ".csv"}
SUPPORTED = TEXT_SUFFIXES | DOCX_SUFFIXES | PDF_SUFFIXES | SHEET_SUFFIXES

_QA_QUESTION = re.compile(r"^\s*(?:Q|q|问|问题|客户问|客户咨询)\s*[:：]\s*(.+)$")
_QA_ANSWER = re.compile(r"^\s*(?:A|a|答|答案|回复)\s*[:：]\s*(.+)$")
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")

# 「Q12：xxx」这种标题 + 「【标准答案】xxx」段落的写法（WPS 产品知识库就是这种）
_Q_HEADING = re.compile(r"^Q\s*\d+\s*[：:]\s*(.+)$", re.IGNORECASE)
_ANSWER_PATTERNS = (
    re.compile(r"^【\s*(?:标准答案|答案)\s*】\s*(.+)$"),
    re.compile(r"^(?:标准答案|答案|答|A)\s*[：:]\s*(.+)$"),
)


@dataclass
class Chunk:
    """一段可检索的知识。"""

    cid: int
    text: str
    source: str
    heading: str = ""
    kind: str = "doc"          # doc | faq
    question: str = ""
    answer: str = ""

    @property
    def label(self) -> str:
        """给模型看的来源标注。"""
        if self.heading:
            return f"{self.source} › {self.heading}"
        return self.source


@dataclass
class Section:
    heading: str
    text: str

    @property
    def short_heading(self) -> str:
        """只取最后一级标题，避免把整条标题路径塞进正文。"""
        return self.heading.split(" › ")[-1].strip() if self.heading else ""


@dataclass
class FileInfo:
    path: Path
    mtime: float
    size: int
    chunks: int = 0
    error: str = ""


@dataclass
class KnowledgeBase:
    """知识库快照。"""

    chunks: List[Chunk] = field(default_factory=list)
    files: List[FileInfo] = field(default_factory=list)
    signature: Tuple = ()
    duplicates: int = 0

    # -- 统计 -------------------------------------------------------------

    @property
    def faq_chunks(self) -> List[Chunk]:
        return [c for c in self.chunks if c.kind == "faq"]

    def stats(self) -> Dict[str, object]:
        return {
            "files": len(self.files),
            "chunks": len(self.chunks),
            "faq": len(self.faq_chunks),
            "chars": sum(len(c.text) for c in self.chunks),
            "errors": [f"{f.path.name}: {f.error}" for f in self.files if f.error],
        }

    # -- 加载 -------------------------------------------------------------

    @classmethod
    def load(cls, dirs: Sequence[Path], cfg: KnowledgeCfg, logger: Optional[logging.Logger] = None) -> "KnowledgeBase":
        logger = logger or log
        kb = cls()
        paths = collect_files(dirs)
        sig: List[Tuple[str, float, int]] = []
        cid = 0
        for path in paths:
            try:
                st = path.stat()
            except OSError:
                continue
            sig.append((str(path), st.st_mtime, st.st_size))
            info = FileInfo(path=path, mtime=st.st_mtime, size=st.st_size)
            try:
                text = read_document(path)
                sections = split_sections(path, text)
                # 表格类文件每行是「列名: 值」，本身就可能以「问题:」开头，
                # 不能再按 Q/A 语法切，否则整行会被当成问句丢掉
                allow_faq = path.suffix.lower() not in SHEET_SUFFIXES
                for section in sections:
                    for chunk in _section_to_chunks(section, path, cfg, start_id=cid,
                                                    allow_faq=allow_faq):
                        kb.chunks.append(chunk)
                        cid += 1
                info.chunks = sum(1 for c in kb.chunks if c.source == _rel(path))
            except Exception as exc:  # 单个文件失败不影响整体
                info.error = f"{type(exc).__name__}: {exc}"
                logger.warning("读取知识文件失败：%s（%s）", path, info.error)
            kb.files.append(info)
        kb.signature = tuple(sig)
        kb.duplicates = _count_duplicates(kb.chunks)
        if kb.duplicates and kb.duplicates >= max(5, len(kb.chunks) // 20):
            log.warning(
                "知识库里有 %d 个重复片段（占 %.0f%%），常见原因是同一份资料放了两种格式"
                "（比如 docx 和导出的 md 同时放在 knowledge/ 里）。建议只留一种。",
                kb.duplicates, 100.0 * kb.duplicates / max(1, len(kb.chunks)),
            )
        if not kb.chunks:
            logger.warning("知识库是空的：请把资料放进 %s", "、".join(str(d) for d in dirs))
        return kb

    def changed_since(self, other: "KnowledgeBase") -> bool:
        return self.signature != other.signature


# ---------------------------------------------------------------------------
# 文件发现与读取
# ---------------------------------------------------------------------------

def collect_files(dirs: Iterable[Path]) -> List[Path]:
    """递归收集支持的知识文件（跳过隐藏文件/临时文件）。"""
    out: List[Path] = []
    seen = set()
    for base in dirs:
        base = Path(base)
        if base.is_file() and base.suffix.lower() in SUPPORTED:
            paths = [base]
        elif base.is_dir():
            paths = sorted(
                p for p in base.rglob("*")
                if p.is_file()
                and p.suffix.lower() in SUPPORTED
                and not p.name.startswith((".", "~$"))
            )
        else:
            continue
        for p in paths:
            key = str(p.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(p)
    return out


def _rel(path: Path) -> str:
    """尽量给出相对项目根的短路径，便于在日志里辨认。"""
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except Exception:
        return path.name


def read_document(path: Path) -> str:
    """按扩展名读取文件纯文本。"""
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return _read_text(path)
    if suffix in DOCX_SUFFIXES:
        return _read_docx(path)
    if suffix in PDF_SUFFIXES:
        return _read_pdf(path)
    if suffix == ".xlsx":
        return _read_xlsx(path)
    if suffix == ".csv":
        return _read_csv(path)
    raise ValueError(f"不支持的文件类型：{suffix}")


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _heading_level(style: str) -> int:
    digits = "".join(ch for ch in style if ch.isdigit())
    return min(6, int(digits)) if digits else 2


def _is_toc(text: str) -> bool:
    return text.replace(" ", "").replace("　", "") in ("目录", "contents")


def _table_lines(table) -> List[str]:
    """Word 表格 → Markdown 表格（行内换行压平，竖线转义）。"""
    rows: List[List[str]] = []
    for row in table.rows:
        cells = [
            (c.text or "").strip().replace("\n", " ").replace("|", "/")
            for c in row.cells
        ]
        if any(cells):
            rows.append(cells)
    if not rows:
        return []
    width = max(len(r) for r in rows)
    lines = ["| " + " | ".join(rows[0] + [""] * (width - len(rows[0]))) + " |"]
    lines.append("|" + "|".join(["---"] * width) + "|")
    for row in rows[1:]:
        lines.append("| " + " | ".join(row + [""] * (width - len(row))) + " |")
    return lines


def _read_docx(path: Path) -> str:
    """按文档顺序读 docx：标题→Markdown 标题，列表→「- 」，表格→Markdown 表格。

    顺序很重要：以前先把所有段落读完再追加所有表格，表格内容会丢掉所属章节
    的上下文，检索时就成了「没有归属的碎片」。
    """
    try:
        from docx import Document  # type: ignore
    except ImportError as exc:
        raise RuntimeError("缺少 python-docx，无法读取 .docx（安装：uv add python-docx）") from exc

    doc = Document(str(path))
    lines: List[str] = []
    in_toc = False
    blocks = doc.iter_inner_content() if hasattr(doc, "iter_inner_content") else doc.paragraphs
    for block in blocks:
        if hasattr(block, "text"):  # 段落
            text = (block.text or "").strip()
            if not text:
                continue
            style = (getattr(block.style, "name", "") or "")
            lower = style.lower()
            if lower.startswith("heading"):
                level = _heading_level(style)
                in_toc = level == 1 and _is_toc(text)
                lines.append("#" * level + " " + text)
                continue
            if in_toc:  # 目录正文（有些文档会把章节名铺成一堆段落）不进气
                continue
            if lower.startswith("list"):
                lines.append("- " + text)
            else:
                lines.append(text)
        else:  # 表格
            if in_toc:
                continue
            lines.extend(_table_lines(block))
    return "\n".join(lines)


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError as exc:
        raise RuntimeError("缺少 pypdf，无法读取 .pdf（安装：uv add pypdf）") from exc

    reader = PdfReader(str(path))
    pages: List[str] = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = text.strip()
        if text:
            pages.append(f"第{i + 1}页\n{text}")
    return "\n\n".join(pages)


def _read_xlsx(path: Path) -> str:
    try:
        from openpyxl import load_workbook  # type: ignore
    except ImportError as exc:
        raise RuntimeError("缺少 openpyxl，无法读取 .xlsx（安装：uv add openpyxl）") from exc

    wb = load_workbook(str(path), read_only=True, data_only=True)
    blocks: List[str] = []
    try:
        for sheet in wb.worksheets:
            rows = [list(r) for r in sheet.iter_rows(values_only=True)]
            if not rows:
                continue
            lines: List[str] = [f"## {sheet.title}"]

            # 表头不一定是第一行：实际报表经常先放标题、副标题。
            # 找前 10 行里第一行「至少两个非空单元格」的当表头。
            header_idx = -1
            for i, row in enumerate(rows[:10]):
                if sum(1 for c in row if c is not None and str(c).strip()) >= 2:
                    header_idx = i
                    break
            if header_idx < 0:
                header_idx = 0

            for row in rows[:header_idx]:
                title = " ".join(str(c).strip() for c in row if c is not None and str(c).strip())
                if title:
                    lines.append(title)

            headers = [str(c).strip() if c is not None else "" for c in rows[header_idx]]
            for row in rows[header_idx + 1:]:
                values = [("" if c is None else str(c).strip()) for c in row]
                filled = [(i, v) for i, v in enumerate(values) if v]
                if not filled:
                    continue
                if len(filled) == 1 and len(filled[0][1]) <= 24:
                    # 只有第一列有内容 → 通常是「一、价格与授权」这种分段标题
                    lines.append(f"### {filled[0][1]}")
                    continue
                pairs = [
                    f"{(headers[i] if i < len(headers) and headers[i] else f'列{i + 1}')}: {v}"
                    for i, v in filled
                ]
                lines.append("；".join(pairs))
            blocks.append("\n".join(lines))
    finally:
        wb.close()
    return "\n\n".join(blocks)


def _read_csv(path: Path) -> str:
    text = _read_text(path)
    reader = csv.reader(text.splitlines())
    try:
        header = next(reader)
    except StopIteration:
        return ""
    headers = [h.strip() for h in header]
    lines: List[str] = []
    for row in reader:
        pairs = []
        for idx, value in enumerate(row):
            value = (value or "").strip()
            if not value:
                continue
            key = headers[idx] if idx < len(headers) and headers[idx] else f"列{idx + 1}"
            pairs.append(f"{key}: {value}")
        if pairs:
            lines.append("；".join(pairs))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 分节与切块
# ---------------------------------------------------------------------------

def split_sections(path: Path, text: str) -> List[Section]:
    """按 Markdown 标题分节。

    docx/xlsx 的读取器也会输出「# 标题」这种行，所以这里不按扩展名判断，
    只要文本里有标题行就按标题切，否则整篇一节。
    """
    if not text.strip():
        return []
    if not any(_MD_HEADING.match(line) for line in text.splitlines()):
        return [Section(heading="", text=text)]

    sections: List[Section] = []
    stack: List[Tuple[int, str]] = []
    buf: List[str] = []

    def flush():
        body = "\n".join(buf).strip()
        heading = " › ".join(title for _, title in stack)
        if body:
            sections.append(Section(heading=heading, text=body))
        buf.clear()

    for line in text.splitlines():
        m = _MD_HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        else:
            buf.append(line)
    flush()
    return sections


def _section_to_chunks(section: Section, path: Path, cfg: KnowledgeCfg, start_id: int,
                       allow_faq: bool = True) -> List[Chunk]:
    """一节 → 若干 doc 片段 + FAQ 片段。

    FAQ 行会被抽出来单独成块，正文里不再重复，避免一个片段里塞十几条无关问答
    把 BM25 分数摊薄。

    两种 FAQ 写法都认：
      1. 正文里的「Q: ... / A: ...」；
      2. 「### Q12：问题」标题 + 下一段「【标准答案】...」（WPS 知识库就是这种）。
    """
    out: List[Chunk] = []
    source = _rel(path)
    body = section.text.strip()
    if not body:
        return out

    heading_faq: Optional[Tuple[str, str]] = None
    prose = body
    if allow_faq:
        heading_faq, answer_idx = _find_heading_faq(section)
        if heading_faq and answer_idx >= 0:
            # 答案那一行由 FAQ 片段承载，不再重复进正文
            lines = body.splitlines()
            prose = "\n".join(l for i, l in enumerate(lines) if i != answer_idx).strip()
        prose, pairs = split_faq_blocks(prose)
        if heading_faq:
            out.append(Chunk(
                cid=start_id,
                text=f"问：{heading_faq[0]}\n答：{heading_faq[1]}",
                source=source,
                heading=section.heading,
                kind="faq",
                question=heading_faq[0],
                answer=heading_faq[1],
            ))
    else:
        prose, pairs = body, []

    for piece in split_long(prose, cfg.chunk_size, cfg.chunk_overlap):
        text = piece.strip()
        if not text:
            continue
        title = section.short_heading
        if title and len(title) <= 60 and not text.startswith(title):
            text = f"{title}\n{text}"
        out.append(Chunk(cid=start_id + len(out), text=text, source=source,
                         heading=section.heading, kind="doc"))

    for question, answer in pairs:
        out.append(Chunk(
            cid=start_id + len(out),
            text=f"问：{question}\n答：{answer}",
            source=source,
            heading=section.heading,
            kind="faq",
            question=question,
            answer=answer,
        ))
    return out


def _find_heading_faq(section: Section) -> Tuple[Optional[Tuple[str, str]], int]:
    """识别「Q12：问题」+「【标准答案】答案」的写法。

    Returns:
        ((问题, 答案), 答案所在行号)；不是这种写法时返回 (None, -1)。
    """
    m = _Q_HEADING.match(section.short_heading or "")
    if not m:
        return None, -1
    question = m.group(1).strip()
    for idx, line in enumerate(section.text.splitlines()):
        text = line.strip()
        for pattern in _ANSWER_PATTERNS:
            am = pattern.match(text)
            if am:
                answer = am.group(1).strip()
                if answer:
                    return (question, answer), idx
    return None, -1


def split_faq_blocks(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """把「Q: ... / A: ...」块从正文里剥出来。

    Returns:
        (剩下的正文, [(问题, 答案), ...])
    """
    lines = text.splitlines()
    prose: List[str] = []
    pairs: List[Tuple[str, str]] = []
    i, n = 0, len(lines)
    while i < n:
        if _QA_QUESTION.match(lines[i]):
            block: List[str] = []
            while i < n and lines[i].strip():
                block.append(lines[i])
                i += 1
            pairs.extend(parse_faq("\n".join(block)))
            continue
        prose.append(lines[i])
        i += 1
    return "\n".join(prose).strip(), pairs


def parse_faq(text: str) -> List[Tuple[str, str]]:
    """从文本里解析「Q: / A:」问答对（也认「问：/ 答：」）。"""
    pairs: List[Tuple[str, str]] = []
    lines = text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        qm = _QA_QUESTION.match(lines[i])
        if not qm:
            i += 1
            continue
        question = qm.group(1).strip()
        i += 1
        answer_lines: List[str] = []
        while i < n:
            am = _QA_ANSWER.match(lines[i])
            if am:
                answer_lines.append(am.group(1).strip())
                i += 1
                break
            if not lines[i].strip() or _QA_QUESTION.match(lines[i]):
                break
            i += 1
        # 答案的续行：直到空行或下一组 Q
        while i < n and lines[i].strip() and not _QA_QUESTION.match(lines[i]):
            answer_lines.append(lines[i].strip())
            i += 1
        answer = " ".join(a for a in answer_lines if a).strip()
        if question and answer:
            pairs.append((question, answer))
    return pairs


def signature_of(dirs: Sequence[Path]) -> Tuple:
    """目录内知识文件的指纹（用于热更新判断）。"""
    items = []
    for path in collect_files(dirs):
        try:
            st = path.stat()
        except OSError:
            continue
        items.append((str(path), st.st_mtime, st.st_size))
    return tuple(items)


def content_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8", errors="replace")).hexdigest()[:12]


def _count_duplicates(chunks: Sequence[Chunk]) -> int:
    """统计正文完全重复的片段数（用来发现「同一份资料放了两遍」）。"""
    seen = set()
    dups = 0
    for chunk in chunks:
        key = (chunk.kind, chunk.text.strip())
        if key in seen:
            dups += 1
        else:
            seen.add(key)
    return dups
