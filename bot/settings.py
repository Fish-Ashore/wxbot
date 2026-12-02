"""配置加载：config.toml + .env 合并成强类型配置对象。

优先级：代码默认值 < config.toml < 环境变量（.env 会被读进 os.environ）。

密钥只从环境变量（.env）读取，绝不写进 config.toml，避免误提交。
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_FALLBACK_REPLY = (
    "这个问题我暂时没查到准确答案，我帮您转接人工客服，稍等一下～"
)
DEFAULT_ERROR_REPLY = "我这边系统有点忙，这个问题建议转人工客服确认，稍等一下～"


class ConfigError(RuntimeError):
    """配置缺失或非法。"""


# ---------------------------------------------------------------------------
# 各个配置段
# ---------------------------------------------------------------------------

@dataclass
class BotCfg:
    """机器人人设。"""

    name: str = "小助手"
    # 识别「@我」时额外认可的别名（群昵称、简称等）
    aliases: List[str] = field(default_factory=list)
    # 追加到系统提示词的自定义要求
    extra_rules: str = ""


@dataclass
class WeChatCfg:
    """微信收发相关。"""

    # 监听的群名（与微信会话列表显示的名称一致）；留空表示所有群
    groups: List[str] = field(default_factory=list)
    # at: 仅被 @ 时回复；keywords: 被 @ 或命中关键词；all: 所有文本消息都回
    trigger: str = "at"
    # trigger = keywords 时生效：消息里出现这些词也算在提问
    keywords: List[str] = field(default_factory=list)
    # 回复时是否再 @ 回客户
    reply_at_back: bool = False
    # 是否忽略自己发的消息（防自问自答）
    ignore_self: bool = True
    # 数据库轮询间隔（秒）
    listen_interval: float = 1.0


@dataclass
class SendCfg:
    """发送策略与防刷屏。"""

    # 发送失败重试次数（仅在明确失败时重试，已送达不重发）
    retries: int = 1
    # 发送后回读数据库确认的等待时间（秒）
    confirm_timeout: float = 6.0
    # 同一会话两次回复的最小间隔（秒）
    cooldown: float = 3.0
    # 每分钟最多回复条数
    max_per_minute: int = 6
    # 超过该秒数的旧消息不回复（防止启动时补答历史）
    stale_after: float = 180.0
    # 知识库没有命中时的兜底话术
    fallback_reply: str = DEFAULT_FALLBACK_REPLY
    # 出错（网络/接口/发送异常）时是否回一句安抚话术
    on_error_reply: bool = True
    error_reply: str = DEFAULT_ERROR_REPLY


@dataclass
class RetrievalCfg:
    """检索参数。"""

    # 送入大模型的知识片段数量
    top_k: int = 4
    # BM25 分数下限，低于它视为「没查到」
    min_score: float = 1.2
    # 查询词覆盖率下限：客户问的关键词，最相关片段至少要盖住这么多
    min_coverage: float = 0.25
    # FAQ 近似命中阈值（0~1，越高越严格）
    faq_threshold: float = 0.82
    # 同义词/别名扩展：{"退款": ["退货", "退钱"]}
    synonyms: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class LLMCfg:
    """大模型接口（OpenAI 兼容）。"""

    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    api_key: str = ""
    temperature: float = 0.3
    max_tokens: int = 400
    timeout: float = 45.0
    # 带入的最近对话条数（让多轮追问能接上）
    max_history: int = 6


@dataclass
class KnowledgeCfg:
    """知识库文件位置与切块。"""

    # 相对项目根目录的目录列表
    dirs: List[str] = field(default_factory=lambda: ["knowledge"])
    chunk_size: int = 600
    chunk_overlap: int = 80
    # 热更新检查间隔（秒），<=0 关闭
    watch_interval: float = 20.0


@dataclass
class LogCfg:
    level: str = "INFO"
    dir: str = "logs"


@dataclass
class CannedCfg:
    """固定应答（replies.toml）。"""

    enabled: bool = True
    file: str = "replies.toml"


@dataclass
class Settings:
    root: Path
    bot: BotCfg
    wechat: WeChatCfg
    send: SendCfg
    retrieval: RetrievalCfg
    llm: LLMCfg
    knowledge: KnowledgeCfg
    logging: LogCfg
    canned: CannedCfg = field(default_factory=CannedCfg)

    # -- 便捷属性 ---------------------------------------------------------

    @property
    def knowledge_dirs(self) -> List[Path]:
        out: List[Path] = []
        for d in self.knowledge.dirs:
            p = Path(d)
            out.append(p if p.is_absolute() else self.root / p)
        return out

    @property
    def log_dir(self) -> Path:
        p = Path(self.logging.dir)
        return p if p.is_absolute() else self.root / p

    @property
    def all_aliases(self) -> List[str]:
        """@ 识别时认可的所有名字。"""
        seen: List[str] = []
        for n in [self.bot.name, *self.bot.aliases]:
            n = (n or "").strip()
            if n and n not in seen:
                seen.append(n)
        return seen

    @property
    def canned_path(self) -> Path:
        p = Path(self.canned.file)
        return p if p.is_absolute() else self.root / p

    def require_api_key(self) -> str:
        if not self.llm.api_key.strip():
            raise ConfigError(
                "未配置 DEEPSEEK_API_KEY。请在项目根目录的 .env 里填写：\n"
                "    DEEPSEEK_API_KEY=sk-xxxxxxxx\n"
                "（可复制 .env.example 改名，密钥不要写进代码或提交到 git）"
            )
        return self.llm.api_key.strip()


# ---------------------------------------------------------------------------
# 读取
# ---------------------------------------------------------------------------

def load_dotenv(path: Path) -> None:
    """把 .env 里的键值写进 os.environ（不覆盖已存在的同名变量）。"""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _get(data: Dict[str, Any], *path: str, default: Any = None) -> Any:
    cur: Any = data
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return [str(v).strip() for v in value if str(v).strip()]


def load_settings(root: Optional[Path] = None, config_path: Optional[Path] = None) -> Settings:
    """加载配置。root 默认是 bot/ 的上一级目录。"""
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env")

    cfg_file = Path(config_path) if config_path else root / "config.toml"
    data: Dict[str, Any] = {}
    if cfg_file.is_file():
        try:
            with cfg_file.open("rb") as f:
                data = tomllib.load(f)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"配置文件 {cfg_file} 格式错误：{exc}") from exc
    elif config_path is not None:
        raise ConfigError(f"配置文件不存在：{cfg_file}")

    bot = BotCfg(
        name=str(_get(data, "bot", "name", default=BotCfg.name)).strip() or "小助手",
        aliases=_as_list(_get(data, "bot", "aliases", default=[])),
        extra_rules=str(_get(data, "bot", "extra_rules", default="")),
    )

    wechat = WeChatCfg(
        groups=_as_list(_get(data, "wechat", "groups", default=[])),
        trigger=str(_get(data, "wechat", "trigger", default="at")).strip().lower(),
        keywords=_as_list(_get(data, "wechat", "keywords", default=[])),
        reply_at_back=bool(_get(data, "wechat", "reply_at_back", default=False)),
        ignore_self=bool(_get(data, "wechat", "ignore_self", default=True)),
        listen_interval=float(_get(data, "wechat", "listen_interval", default=1.0)),
    )
    if wechat.trigger not in ("at", "keywords", "all"):
        raise ConfigError("wechat.trigger 只能是 'at'、'keywords' 或 'all'")
    if wechat.trigger == "keywords" and not wechat.keywords:
        raise ConfigError("wechat.trigger = 'keywords' 时必须配置 [wechat].keywords")

    send = SendCfg(
        retries=max(0, int(_get(data, "send", "retries", default=1))),
        confirm_timeout=max(0.5, float(_get(data, "send", "confirm_timeout", default=6.0))),
        cooldown=max(0.0, float(_get(data, "send", "cooldown", default=3.0))),
        max_per_minute=max(1, int(_get(data, "send", "max_per_minute", default=6))),
        stale_after=max(0.0, float(_get(data, "send", "stale_after", default=180.0))),
        fallback_reply=str(_get(data, "send", "fallback_reply", default=DEFAULT_FALLBACK_REPLY)),
        on_error_reply=bool(_get(data, "send", "on_error_reply", default=True)),
        error_reply=str(_get(data, "send", "error_reply", default=DEFAULT_ERROR_REPLY)),
    )

    syn_raw = _get(data, "retrieval", "synonyms", default={}) or {}
    synonyms: Dict[str, List[str]] = {}
    if isinstance(syn_raw, dict):
        for k, v in syn_raw.items():
            words = _as_list(v)
            if k and words:
                synonyms[str(k)] = words

    retrieval = RetrievalCfg(
        top_k=max(1, int(_get(data, "retrieval", "top_k", default=4))),
        min_score=float(_get(data, "retrieval", "min_score", default=1.2)),
        min_coverage=min(1.0, max(0.0, float(_get(data, "retrieval", "min_coverage", default=0.25)))),
        faq_threshold=min(1.0, max(0.0, float(_get(data, "retrieval", "faq_threshold", default=0.82)))),
        synonyms=synonyms,
    )

    env_base = os.environ.get("DEEPSEEK_BASE_URL", "").strip()
    env_model = os.environ.get("DEEPSEEK_MODEL", "").strip()
    llm = LLMCfg(
        base_url=(env_base or str(_get(data, "llm", "base_url", default=LLMCfg.base_url))).rstrip("/"),
        model=env_model or str(_get(data, "llm", "model", default=LLMCfg.model)),
        api_key=os.environ.get("DEEPSEEK_API_KEY", "").strip(),
        temperature=float(_get(data, "llm", "temperature", default=0.3)),
        max_tokens=max(32, int(_get(data, "llm", "max_tokens", default=400))),
        timeout=max(5.0, float(_get(data, "llm", "timeout", default=45.0))),
        max_history=max(0, int(_get(data, "llm", "max_history", default=6))),
    )
    # 兼容传入完整 endpoint 的写法
    if llm.base_url.endswith("/chat/completions"):
        llm.base_url = llm.base_url[: -len("/chat/completions")]

    knowledge = KnowledgeCfg(
        dirs=_as_list(_get(data, "knowledge", "dirs", default=["knowledge"])) or ["knowledge"],
        chunk_size=max(120, int(_get(data, "knowledge", "chunk_size", default=600))),
        chunk_overlap=max(0, int(_get(data, "knowledge", "chunk_overlap", default=80))),
        watch_interval=float(_get(data, "knowledge", "watch_interval", default=20.0)),
    )

    logging_cfg = LogCfg(
        level=str(_get(data, "logging", "level", default="INFO")).upper(),
        dir=str(_get(data, "logging", "dir", default="logs")),
    )

    canned = CannedCfg(
        enabled=bool(_get(data, "canned", "enabled", default=True)),
        file=str(_get(data, "canned", "file", default="replies.toml")),
    )

    return Settings(
        root=root,
        bot=bot,
        wechat=wechat,
        send=send,
        retrieval=retrieval,
        llm=llm,
        knowledge=knowledge,
        logging=logging_cfg,
        canned=canned,
    )
