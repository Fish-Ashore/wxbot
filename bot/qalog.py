"""问答日志：每次回复落一行 JSON，方便复盘和改知识库。"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional


class QALog:
    """追加写 logs/qa.jsonl；超过大小自动切成 qa.1.jsonl。"""

    def __init__(self, log_dir: Path, filename: str = "qa.jsonl", max_bytes: int = 5 * 1024 * 1024):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / filename
        self.max_bytes = max_bytes
        self._lock = threading.Lock()

    def write(self, record: Dict[str, Any]) -> None:
        record.setdefault("ts", time.strftime("%Y-%m-%d %H:%M:%S"))
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            try:
                self._rotate_if_needed()
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError:
                pass

    def _rotate_if_needed(self) -> None:
        try:
            if self.path.exists() and self.path.stat().st_size >= self.max_bytes:
                os.replace(self.path, self.dir / (self.path.stem + ".1" + self.path.suffix))
        except OSError:
            pass

    def tail(self, n: int = 20) -> list:
        """最近 n 条记录（给 CLI 看）。"""
        if not self.path.exists():
            return []
        out = []
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except OSError:
            return []
        return out[-n:]


def summarize_hits(hits, limit: int = 3) -> list:
    """把检索结果压成可写日志的精简结构。"""
    out = []
    for hit in hits[:limit]:
        out.append({
            "source": hit.chunk.source,
            "heading": hit.chunk.heading,
            "kind": hit.chunk.kind,
            "score": hit.score,
            "text": hit.chunk.text[:120],
        })
    return out
