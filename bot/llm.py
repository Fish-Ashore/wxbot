"""DeepSeek（OpenAI 兼容）对话接口。

只用标准库 urllib，不额外引入 requests/httpx；失败会重试，重试仍失败抛 LLMError，
由上层决定是安抚客户还是静默记录。
"""
from __future__ import annotations

import json
import logging
import socket
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from .settings import LLMCfg

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """大模型接口调用失败。"""


class LLMClient:
    """最小可用的 chat/completions 客户端。"""

    def __init__(self, cfg: LLMCfg):
        self.cfg = cfg
        self._url = cfg.base_url.rstrip("/") + "/chat/completions"
        self._retries = 2

    # -- 公共接口 ---------------------------------------------------------

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """发一次对话请求，返回模型正文。"""
        api_key = (self.cfg.api_key or "").strip()
        if not api_key:
            raise LLMError("未配置 DEEPSEEK_API_KEY，无法调用大模型")

        payload: Dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": self.cfg.max_tokens if max_tokens is None else max_tokens,
            "stream": False,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        last_error: Optional[Exception] = None
        for attempt in range(self._retries + 1):
            try:
                data = self._post(body, api_key)
                return self._extract_content(data)
            except LLMError as exc:
                last_error = exc
                if not getattr(exc, "retryable", True):
                    raise
            except Exception as exc:  # noqa: BLE001 - 兜住所有网络异常
                last_error = exc
            if attempt < self._retries:
                delay = 1.2 * (attempt + 1)
                log.warning("大模型调用失败（%s），%.1fs 后重试", last_error, delay)
                time.sleep(delay)

        raise LLMError(f"大模型调用失败：{last_error}")

    def ping(self) -> str:
        """连通性自检：发一句最短的请求。"""
        return self.chat(
            [{"role": "user", "content": "回复两个字：正常"}],
            temperature=0,
            max_tokens=8,
        )

    # -- 内部 -------------------------------------------------------------

    def _post(self, body: bytes, api_key: str) -> Dict[str, Any]:
        req = urllib.request.Request(
            self._url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "User-Agent": "wxauto-cs-bot/0.1",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            err = LLMError(f"HTTP {exc.code}：{detail or exc.reason}")
            # 4xx（除 429）通常是配置问题，重试没用
            err.retryable = exc.code == 429 or exc.code >= 500  # type: ignore[attr-defined]
            raise err from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
            raise LLMError(f"网络错误：{exc}") from exc

        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError(f"接口返回的不是 JSON：{raw[:200]}") from exc

    @staticmethod
    def _extract_content(data: Dict[str, Any]) -> str:
        try:
            choice = data["choices"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"接口返回格式异常：{str(data)[:200]}") from exc
        message = choice.get("message") or {}
        content = message.get("content")
        if not content:
            # 有些模型把正文放在 reasoning_content 之外的字段，退一步再找
            content = choice.get("text") or ""
        content = (content or "").strip()
        if not content:
            raise LLMError("模型返回了空内容")
        return content

    def describe(self) -> str:
        return f"{self.cfg.model} @ {self.cfg.base_url}"
