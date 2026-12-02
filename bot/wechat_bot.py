"""微信收发闭环：数据库监听收消息 + UI 自动化发消息。

收：wechatauto.db.Listener 轮询本地消息库（不占鼠标、不抢窗口）。
发：wechatauto.guia.WeChatGUI，发送后用数据库回读确认（verify=True）。

设计要点：
- 只监听配置里的群；群里只在被 @ 时回复（可配 all）。
- 自己的消息、重复消息、过旧消息、超频消息一律跳过。
- 发送串行化（界面只有一个输入框），失败按配置重试，已确认送达绝不重发。
"""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

from .answerer import Answerer
from .logsetup import reinstall as reinstall_logging
from .logsetup import silence_wechatauto_side_effects
from .qalog import QALog, summarize_hits
from .settings import Settings
from .textutil import normalize, squeeze, strip_mention, truncate

log = logging.getLogger(__name__)


@dataclass
class ChatTarget:
    """要盯的一个群。"""

    username: str                 # xxx@chatroom
    name: str                     # 会话显示名（发送时用它定位）
    aliases: Tuple[str, ...] = ()  # 群里 @ 机器人时可能用的名字

    def __str__(self) -> str:
        return self.name or self.username


class WeChatBot:
    """把 Answerer 接到微信上。"""

    def __init__(self, settings: Settings, answerer: Optional[Answerer] = None):
        self.settings = settings
        self.answerer = answerer or Answerer(settings)
        self.qa_log = QALog(settings.log_dir)

        self.db = None
        self.gui = None
        self.self_wxid = ""
        self.self_names: List[str] = []
        self.chats: List[ChatTarget] = []

        self._listener = None
        self._stop = threading.Event()
        self._send_lock = threading.Lock()
        self._last_reply: Dict[str, float] = {}
        self._reply_times: Deque[float] = deque(maxlen=100)
        self._histories: Dict[str, Deque[Tuple[str, str]]] = defaultdict(
            lambda: deque(maxlen=max(2, settings.llm.max_history))
        )
        self._seen: set = set()
        self._seen_order: Deque[str] = deque(maxlen=3000)
        self._member_cache: Dict[str, Tuple[str, ...]] = {}
        self._name_cache: Dict[str, str] = {}
        self._last_member_refresh = 0.0
        self._last_kb_check = 0.0
        self._send_hint_shown = False

    # ------------------------------------------------------------------
    # 启动与发现
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """连接微信本地数据库（只读）。"""
        from wechatauto.db import WeChatDB

        # wechatauto 导入时会重置根日志处理器，这里把我们的日志重新挂回去
        silence_wechatauto_side_effects()
        reinstall_logging(self.settings)
        self.db = WeChatDB()
        info = self.db.get_self_info() or {}
        self.self_wxid = info.get("username", "") or ""
        self.self_names = [n for n in (info.get("nick_name"), info.get("remark")) if n]
        log.info("已连接微信：%s（%s）", info.get("nick_name") or self.self_wxid, self.self_wxid)

    def resolve_chats(self) -> List[ChatTarget]:
        """把配置里的群名解析成会话 username。"""
        if self.db is None:
            raise RuntimeError("请先调用 connect()")
        groups = self.db.get_groups() or []
        if not groups:
            raise RuntimeError("没有找到任何群聊，请确认微信已登录且有群")

        by_name = {g.get("name"): g for g in groups if g.get("name")}
        by_id = {g.get("username"): g for g in groups if g.get("username")}

        wanted = [w.strip() for w in self.settings.wechat.groups if w.strip()]
        selected = []
        if wanted:
            missing = []
            for w in wanted:
                g = by_name.get(w) or by_id.get(w)
                if not g:
                    missing.append(w)
                    continue
                if g not in selected:
                    selected.append(g)
            if missing:
                available = "、".join(sorted(n for n in by_name if n)[:20]) or "（无）"
                log.error("配置里的群没找到：%s；当前可用群：%s", "、".join(missing), available)
        else:
            selected = list(groups)
            log.info("未配置群名，将监听全部 %d 个群（仍需 @ 才会回复）", len(selected))

        chats: List[ChatTarget] = []
        for g in selected:
            username = g.get("username") or ""
            name = (g.get("name") or "").strip() or username
            if not username:
                continue
            chats.append(ChatTarget(
                username=username,
                name=name,
                aliases=tuple(self._aliases_for(username)),
            ))
        return chats

    def _aliases_for(self, chatroom: str) -> List[str]:
        """@ 识别用的名字：配置别名 + 自己的昵称/备注 + 群昵称。"""
        names: List[str] = list(self.settings.all_aliases)
        for n in self.self_names:
            if n and n not in names:
                names.append(n)
        nickname = self._group_self_nickname(chatroom)
        if nickname and nickname not in names:
            names.append(nickname)
        return names

    def _group_self_nickname(self, chatroom: str) -> str:
        """自己在某个群里的群昵称（可能与好友昵称不同）。"""
        if chatroom not in self._member_cache:
            self._load_group_members(chatroom)
        return self._name_cache.get(f"self:{chatroom}", "")

    def _load_group_members(self, chatroom: str) -> Tuple[Tuple[str, str], ...]:
        """拉一次群成员，缓存 (username, 显示名)，并记下自己的群昵称。"""
        items: List[Tuple[str, str]] = []
        try:
            for m in (self.db.get_group_members(chatroom) if self.db else []):
                uname = m.get("username") or ""
                display = (m.get("nick_name") or m.get("remark") or "").strip()
                if uname:
                    items.append((uname, display))
                    self._name_cache[uname] = display or uname
                    if uname == self.self_wxid and display:
                        self._name_cache[f"self:{chatroom}"] = display
        except Exception as exc:  # 群成员读取失败不影响收发
            log.debug("读取群成员失败（%s）：%r", chatroom, exc)
        self._member_cache[chatroom] = tuple(items)
        self._last_member_refresh = time.time()
        return self._member_cache[chatroom]

    def refresh_members(self, force: bool = False) -> None:
        """定期刷新群成员昵称（群昵称会改）。"""
        if not force and time.time() - self._last_member_refresh < 600:
            return
        for chat in self.chats:
            self._load_group_members(chat.username)
            chat.aliases = tuple(self._aliases_for(chat.username))

    def display_name(self, username: str) -> str:
        """群成员的显示名（陌生人也能拿到群昵称）。"""
        if not username:
            return "客户"
        if username == self.self_wxid:
            return self.settings.bot.name
        cached = self._name_cache.get(username)
        if cached:
            return cached
        try:
            name = (self.db.get_nickname(username) or "").strip() if self.db else ""
        except Exception:
            name = ""
        if not name:
            name = username
        self._name_cache[username] = name
        return name

    # ------------------------------------------------------------------
    # 发送
    # ------------------------------------------------------------------

    def ensure_gui(self) -> None:
        """确保 UI 自动化实例可用（微信窗口必须开着）。"""
        if self.gui is not None:
            try:
                if self.gui.is_alive():
                    return
            except Exception:
                pass
            log.warning("微信窗口失联，重新绑定")

        from wechatauto.guia import WeChatGUI

        # 导入 wechatauto 会重置日志处理器，绑窗口后重新挂上
        reinstall_logging(self.settings)
        self.gui = WeChatGUI()

    def confirm_sent(self, chat: ChatTarget, text: str, since: float,
                     timeout: float = 6.0) -> bool:
        """自己回读数据库确认消息真的落到目标会话。

        不用 wechatauto 自带的 verify：它把「自己发的消息」硬编码成
        sender_id == 2，而实测这个账号在群里是 1，导致发成功也永远判失败，
        上层一重试就重复发送。这里按 sender_username 比对，更可靠。
        """
        if self.db is None:
            return True  # 没有数据库可用时只能信库的返回值
        target = text.strip()
        deadline = time.time() + max(0.5, timeout)
        while True:
            rows = []
            try:
                rows = self.db.get_messages(chat.username, limit=10) or []
            except Exception as exc:  # noqa: BLE001
                log.debug("回读消息失败：%r", exc)
            for row in rows:
                if (row.get("content") or "").strip() != target:
                    continue
                if float(row.get("create_time") or 0) < since - 5:
                    continue
                sender = row.get("sender_username") or ""
                if sender == self.self_wxid:
                    return True
            if time.time() >= deadline:
                return False
            time.sleep(0.8)

    def send_text(self, chat: ChatTarget, text: str, at_member: str = "") -> bool:
        """往群里发一条文本，返回是否确认送达。

        只在「明确没发出去」时重试；一旦界面已经执行过发送（哪怕数据库没读到），
        一律不重发，避免客户群里出现重复消息。
        """
        if not text.strip():
            return False
        cfg = self.settings.send
        at_back = self.settings.wechat.reply_at_back
        with self._send_lock:
            self.ensure_gui()
            # 先确认目标会话真的打开了：UIA 不可用时库会退到坐标点击，
            # 对着当前窗口瞎点就可能把消息发进别的会话
            try:
                opened = bool(self.gui.open_chat(chat.name))
            except Exception as exc:  # noqa: BLE001
                log.error("打开会话异常：%r", exc)
                opened = False
            if not opened:
                log.error("无法打开会话「%s」，本次不发送（避免发到别的会话）", chat.name)
                return False
            for attempt in range(cfg.retries + 1):
                since = time.time()
                resp = None
                try:
                    if at_back and at_member:
                        at_resp = self.gui.at_member(at_member, text, who=chat.name, verify=False)
                        if at_resp:
                            resp = at_resp
                        else:
                            log.warning("@ 回复失败（%s），改用普通消息：%s", attempt + 1,
                                        at_resp.get("message") if isinstance(at_resp, dict) else at_resp)
                    if resp is None:
                        resp = self.gui.send_msg(text, who=chat.name, verify=False)
                except Exception as exc:  # noqa: BLE001 - 单条发送失败不影响机器人
                    log.error("发送异常（第 %d 次）：%r", attempt + 1, exc)
                    resp = None

                message = resp.get("message") if isinstance(resp, dict) else str(resp or "")
                if resp and self.confirm_sent(chat, text, since, cfg.confirm_timeout):
                    return True

                uncertain = any(
                    key in message for key in ("已操作发送", "未确认", "已尝试发送")
                )
                if resp and not uncertain:
                    # 库说成功，但库里查不到 → 同样按"不确定"处理，不重发
                    uncertain = True
                if uncertain:
                    log.error("发送结果不确定（%s），已按「不重复发送」处理，请人工确认：%s",
                              message or "数据库未确认", text[:40])
                    return False

                log.warning("发送失败（第 %d 次）：%s", attempt + 1, message or "无返回")
                if attempt < cfg.retries:
                    time.sleep(1.0 + attempt)

            if not self._send_hint_shown:
                self._send_hint_shown = True
                log.error(
                    "发送连续失败。常见原因：①微信以管理员身份运行，而当前终端是普通权限"
                    "（请用同样权限启动终端，或让微信以普通权限运行）；②微信窗口被最小化到托盘；"
                    "③窗口停在朋友圈/通讯录页。可用 `python main.py send \"测试\" --to 文件传输助手` 单独验证。"
                )
        return False

    # ------------------------------------------------------------------
    # 收消息
    # ------------------------------------------------------------------

    def _remember(self, key: str) -> bool:
        """记录已处理消息；返回 True 表示是重复消息。"""
        if key in self._seen:
            return True
        self._seen.add(key)
        self._seen_order.append(key)
        while len(self._seen) > len(self._seen_order):
            # deque 满了会自己丢最旧的，这里同步清掉集合里的残留
            self._seen = set(self._seen_order)
        return False

    def _rate_limited(self) -> bool:
        now = time.time()
        while self._reply_times and now - self._reply_times[0] > 60:
            self._reply_times.popleft()
        return len(self._reply_times) >= self.settings.send.max_per_minute

    def _on_message(self, chat: ChatTarget, msg: dict, _listener=None) -> None:
        """Listener 回调：每个会话一个线程，按消息顺序执行。"""
        try:
            self.handle_message(chat, msg)
        except Exception as exc:  # noqa: BLE001 - 回调异常不能拖垮监听
            log.exception("处理消息出错：%r", exc)

    def handle_message(self, chat: ChatTarget, msg: dict) -> Optional[str]:
        """单条消息的完整处理流程；返回实际发送的文本（未发送返回 None）。"""
        settings = self.settings
        if (msg.get("type") or "") != "文本":
            log.debug("跳过非文本消息（%s）：%s", msg.get("type"), truncate(str(msg.get("content")), 40))
            return None

        content = squeeze(msg.get("content") or "")
        if not content:
            return None

        sender = msg.get("sender_username") or ""
        if settings.wechat.ignore_self and (sender == self.self_wxid or msg.get("sender_id") == 2):
            return None

        key = f"{chat.username}:{msg.get('local_id')}"
        if self._remember(key):
            return None

        ts = float(msg.get("create_time") or 0)
        if ts and settings.send.stale_after > 0 and time.time() - ts > settings.send.stale_after:
            log.info("[%s] 跳过过旧消息（%.0fs 前）：%s", chat.name,
                     time.time() - ts, truncate(content, 30))
            return None

        question, mentioned = strip_mention(content, chat.aliases)
        trigger = settings.wechat.trigger
        if trigger == "at":
            if not mentioned:
                return None
        elif trigger == "keywords":
            if not mentioned:
                flat = normalize(content)
                keyword = next(
                    (k for k in settings.wechat.keywords if k and normalize(k) in flat),
                    "",
                )
                if not keyword:
                    return None
                log.info("[%s] 命中关键词「%s」，按提问处理", chat.name, keyword)
        # trigger = all 时不看 @，所有文本消息都当提问

        question = (question or "").strip()
        if not question:
            return None

        if self._rate_limited():
            log.warning("[%s] 已达每分钟回复上限（%d 条），跳过：%s",
                        chat.name, settings.send.max_per_minute, truncate(question, 40))
            return None

        # 节奏控制：同一会话不连续秒回，像真人一点
        wait = settings.send.cooldown - (time.time() - self._last_reply.get(chat.username, 0.0))
        if wait > 0:
            time.sleep(min(wait, 5.0))

        sender_name = self.display_name(sender)
        history = list(self._histories[chat.username])
        log.info("[%s] %s：%s", chat.name, sender_name, truncate(question, 60))

        answer = self.answerer.answer(question, history)
        if answer.empty:
            log.warning("[%s] 生成内容为空，未发送", chat.name)
            return None

        sent = self.send_text(chat, answer.text,
                              at_member=sender_name if settings.wechat.reply_at_back else "")
        if sent:
            self._last_reply[chat.username] = time.time()
            self._reply_times.append(time.time())
            self._histories[chat.username].append(("user", question))
            self._histories[chat.username].append(("assistant", answer.text))
            log.info("[%s] 已回复（%s，%.1fs）：%s", chat.name, answer.kind,
                     answer.latency, truncate(answer.text, 80))
        else:
            log.error("[%s] 回复发送失败：%s", chat.name, truncate(answer.text, 60))

        self.qa_log.write({
            "chat": chat.name,
            "chatroom": chat.username,
            "sender": sender_name,
            "sender_username": sender,
            "question": question,
            "answer": answer.text,
            "kind": answer.kind,
            "sent": bool(sent),
            "latency": round(answer.latency, 2),
            "faq_score": answer.faq_score,
            "best_score": answer.best_score,
            "coverage": answer.coverage,
            "hits": summarize_hits(answer.hits),
            "error": answer.error,
        })
        return answer.text if sent else None

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------

    def run(self) -> None:
        """阻塞运行，Ctrl+C 退出。"""
        from wechatauto.db import Listener

        settings = self.settings
        self.connect()
        self.chats = self.resolve_chats()
        if not self.chats:
            raise RuntimeError("没有可监听的群：请检查 config.toml 里的 [wechat].groups")

        self.answerer.load()
        for chat in self.chats:
            self._load_group_members(chat.username)
            chat.aliases = tuple(self._aliases_for(chat.username))
            log.info("监听群：%s（%s），@ 识别名：%s",
                     chat.name, chat.username, "、".join(chat.aliases))

        self.ensure_gui()

        state_dir = settings.root / ".state"
        state_dir.mkdir(parents=True, exist_ok=True)
        listener = Listener(
            self.db,
            interval=max(0.5, settings.wechat.listen_interval),
            watermark_file=str(state_dir / "listener_watermark.json"),
        )
        for chat in self.chats:
            listener.add_listener(
                chat.username,
                lambda msg, lst, _chat=chat: self._on_message(_chat, msg, lst),
            )
        self._listener = listener
        listener.start()
        log.info("机器人已启动：%s（Ctrl+C 停止）", self.answerer.llm.describe())

        try:
            while not self._stop.is_set():
                time.sleep(1.0)
                self._maintenance()
        except KeyboardInterrupt:
            log.info("收到 Ctrl+C，正在停止…")
        finally:
            self.stop()

    def _maintenance(self) -> None:
        """知识库热更新、群昵称刷新、窗口存活检查。"""
        now = time.time()
        interval = self.settings.knowledge.watch_interval
        if interval > 0 and now - self._last_kb_check >= interval:
            self._last_kb_check = now
            try:
                self.answerer.reload_if_changed()
            except Exception as exc:  # noqa: BLE001
                log.warning("知识库热更新失败：%r", exc)
        if now - self._last_member_refresh >= 600:
            try:
                self.refresh_members(force=True)
            except Exception as exc:  # noqa: BLE001
                log.debug("刷新群成员失败：%r", exc)
        try:
            if self.gui is not None and not self.gui.is_alive():
                log.warning("微信窗口可能已关闭，下次发送时重新绑定")
                self.gui = None
        except Exception:
            self.gui = None

    def stop(self) -> None:
        self._stop.set()
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception as exc:  # noqa: BLE001
                log.warning("停止监听出错：%r", exc)
            self._listener = None
        log.info("机器人已停止")
