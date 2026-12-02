"""命令行入口：常驻运行、离线试答、检索调试、消息抓取。

    python main.py                     常驻运行客服机器人
    python main.py sim "发货要多久"     不碰微信，走完整检索+大模型，打印将要发的内容
    python main.py retrieve "退货"      只看检索命中了哪些知识片段
    python main.py index               看知识库加载情况
    python main.py dump --chat 测试群   抓最近的库消息（排查 @ 识别问题用）
    python main.py send "测试" --to 测试群   直接发一条（验证 UI 自动化是否可用）
    python main.py check               自检：配置/数据库/窗口/知识库
    python main.py groups              列出所有群
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

from .answerer import Answerer
from .knowledge import KnowledgeBase
from .logsetup import setup_logging
from .settings import ConfigError, Settings, load_settings

log = logging.getLogger("bot.cli")


# ---------------------------------------------------------------------------
# 基础设施
# ---------------------------------------------------------------------------

def _prepare_console() -> None:
    try:
        os.system("chcp 65001 >nul 2>&1")
    except Exception:
        pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass


def load_settings_or_exit(args) -> Settings:
    try:
        return load_settings(config_path=Path(args.config) if getattr(args, "config", None) else None)
    except ConfigError as exc:
        print(f"配置有问题：{exc}", file=sys.stderr)
        raise SystemExit(2)


# ---------------------------------------------------------------------------
# 子命令
# ---------------------------------------------------------------------------

def cmd_run(args) -> int:
    from .singleton import SingleInstance
    from .wechat_bot import WeChatBot

    settings = load_settings_or_exit(args)
    setup_logging(settings, verbose=args.verbose)
    settings.require_api_key()

    if args.dry_run:
        log.info("试运行模式：不监听、不发送，只校验配置与知识库")
        answerer = Answerer(settings)
        answerer.load()
        print(f"配置正常；模型：{answerer.llm.describe()}")
        return 0

    inst = SingleInstance()
    if not inst.acquire():
        log.error("已经有一个机器人在运行（同一账号开两个会让客户收到重复回复）。"
                  "要重启的话先关掉旧窗口，或结束旧的 python 进程。")
        return 1

    bot = WeChatBot(settings)
    try:
        bot.run()
    except KeyboardInterrupt:
        bot.stop()
    finally:
        inst.release()
    return 0


def cmd_sim(args) -> int:
    settings = load_settings_or_exit(args)
    setup_logging(settings, verbose=args.verbose)
    answerer = Answerer(settings)
    answerer.load()

    question = args.question
    result = answerer.retrieve(question)
    print(f"\n问题：{question}")
    print(f"检索：{result.summary()}")
    for i, hit in enumerate(result.hits, 1):
        print(f"  [{i}] {hit.score:.2f}  {hit.chunk.label}")
        print(f"      {hit.chunk.text[:90].replace(chr(10), ' ')}")
    if result.faq is not None:
        print(f"  FAQ 直答：{result.faq.question}（{result.faq_score:.2f}）")

    try:
        answer = answerer.answer(question)
    except ConfigError as exc:
        print(f"\n无法调用模型：{exc}", file=sys.stderr)
        return 2

    print(f"\n回复（{answer.kind}，{answer.latency:.1f}s）：")
    print("  " + (answer.text or "（空）"))
    if answer.error:
        print(f"  错误：{answer.error}")
    return 0


def cmd_retrieve(args) -> int:
    settings = load_settings_or_exit(args)
    setup_logging(settings)
    kb = KnowledgeBase.load(settings.knowledge_dirs, settings.knowledge)
    from .retriever import Retriever

    retriever = Retriever(kb, settings.retrieval)
    result = retriever.retrieve(args.question)
    print(f"问题：{args.question}")
    print(f"结论：{'能回答' if retriever.is_relevant(result) else '判定为查不到'}（{result.summary()}）")
    for i, hit in enumerate(result.hits[: args.top], 1):
        print(f"\n[{i}] 分数 {hit.score:.2f}  {hit.chunk.label}")
        print("    " + hit.chunk.text[:220].replace("\n", "\n    "))
    if args.show_context:
        print("\n--- 送入模型的上下文 ---")
        print(retriever.build_context(result))
    return 0


def cmd_index(args) -> int:
    settings = load_settings_or_exit(args)
    setup_logging(settings)
    kb = KnowledgeBase.load(settings.knowledge_dirs, settings.knowledge)
    stats = kb.stats()
    print(f"目录：{'、'.join(str(d) for d in settings.knowledge_dirs)}")
    print(f"文件 {stats['files']} 个，片段 {stats['chunks']} 个，FAQ {stats['faq']} 条，"
          f"共 {stats['chars']} 字")
    for f in kb.files:
        flag = f"  ✗ {f.error}" if f.error else ""
        print(f"  - {f.path.name}（{f.chunks} 段，{f.size / 1024:.1f} KB）{flag}")
    if not kb.chunks:
        print("\n知识库为空：把 .md/.txt/.docx/.pdf/.xlsx/.csv 放进 knowledge/ 目录即可。")
    return 0


def cmd_dump(args) -> int:
    """抓最近的消息原始记录，用来确认真实库里 @ 长什么样。"""
    from wechatauto.db import WeChatDB

    settings = load_settings_or_exit(args)
    setup_logging(settings)
    db = WeChatDB()

    chats = []
    if args.chat:
        target = args.chat.strip()
        for g in db.get_groups() or []:
            if target in (g.get("name"), g.get("username")):
                chats.append((g.get("username"), g.get("name")))
        if not chats:
            print(f"没找到群：{target}", file=sys.stderr)
            return 2
    else:
        chats = [(g.get("username"), g.get("name")) for g in (db.get_groups() or [])]

    names = {u: n for u, n in chats}
    for username in names:
        rows = db.get_messages(username, limit=args.limit)
        print(f"\n=== {names[username] or username}（{username}）最近 {len(rows)} 条 ===")
        for row in reversed(rows):
            ts = time.strftime("%m-%d %H:%M:%S", time.localtime(row.get("create_time") or 0))
            sender = row.get("sender_username") or f"id:{row.get('sender_id')}"
            content = repr(row.get("content")) if args.raw else str(row.get("content"))[:120]
            print(f"[{ts}] {row.get('type')} {sender}: {content}")
    return 0


def cmd_send(args) -> int:
    from .wechat_bot import ChatTarget, WeChatBot

    settings = load_settings_or_exit(args)
    setup_logging(settings, verbose=args.verbose)
    bot = WeChatBot(settings)
    bot.connect()
    chats = bot.resolve_chats()
    target = None
    for chat in chats:
        if args.to in (chat.name, chat.username):
            target = chat
            break
    if target is None:
        # 不在监听列表里也允许发（比如用「文件传输助手」自检发送链路）
        try:
            for hit in bot.db.search_contact(args.to) or []:
                uname = hit.get("username")
                if not uname:
                    continue
                target = ChatTarget(
                    username=uname,
                    name=(hit.get("remark") or hit.get("nick_name") or args.to),
                )
                break
        except Exception as exc:  # noqa: BLE001
            log.debug("按昵称查找会话失败：%r", exc)
    if target is None:
        print(f"目标不在监听列表里：{args.to}（可用：{'、'.join(c.name for c in chats)}）", file=sys.stderr)
        return 2
    bot.ensure_gui()
    ok = bot.send_text(target, args.text)
    print("发送成功并已在数据库确认" if ok else "发送失败，详见日志")
    return 0 if ok else 1


def cmd_check(args) -> int:
    from .answerer import Answerer

    settings = load_settings_or_exit(args)
    setup_logging(settings, verbose=args.verbose)
    problems: List[str] = []

    print("== 配置 ==")
    print(f"  人设：{settings.bot.name}（@ 别名：{'、'.join(settings.all_aliases)}）")
    print(f"  触发：{settings.wechat.trigger}；群：{'、'.join(settings.wechat.groups) or '全部群'}")
    print(f"  模型：{settings.llm.model} @ {settings.llm.base_url}")
    if not settings.llm.api_key:
        problems.append("没有 DEEPSEEK_API_KEY（.env 未配置或未生效）")
    else:
        key = settings.llm.api_key
        print(f"  API Key：{key[:6]}…{key[-4:]}（长度 {len(key)}）")

    print("\n== 知识库 ==")
    kb = KnowledgeBase.load(settings.knowledge_dirs, settings.knowledge)
    stats = kb.stats()
    print(f"  {stats['files']} 个文件 / {stats['chunks']} 个片段 / FAQ {stats['faq']} 条")
    if not kb.chunks:
        problems.append("知识库为空，回复会一直走兜底话术")

    print("\n== 微信 ==")
    try:
        from wechatauto.db import WeChatDB

        db = WeChatDB()
        info = db.get_self_info() or {}
        groups = db.get_groups() or []
        print(f"  账号：{info.get('nick_name')}（{info.get('username')}）")
        print(f"  群数量：{len(groups)}")
        for g in groups[:10]:
            print(f"    - {g.get('name')}（{g.get('member_count')} 人）")
        if settings.wechat.groups:
            known = {g.get("name") for g in groups}
            for name in settings.wechat.groups:
                if name not in known:
                    problems.append(f"配置的群不存在：{name}")
    except Exception as exc:
        problems.append(f"读取微信数据库失败：{exc}")

    try:
        from wechatauto.guia import WeChatGUI

        gui = WeChatGUI()
        print(f"  窗口：已绑定 hwnd={gui.main_hwnd}")
    except Exception as exc:
        problems.append(f"绑定微信窗口失败（发送会不可用）：{exc}")

    if args.llm:
        print("\n== 模型连通性 ==")
        try:
            answerer = Answerer(settings)
            print("  返回：" + answerer.llm.ping())
        except Exception as exc:
            problems.append(f"模型调用失败：{exc}")

    print("\n== 结论 ==")
    if problems:
        for p in problems:
            print(f"  ✗ {p}")
        return 1
    print("  ✓ 一切正常，可以 python main.py 启动了")
    return 0


def cmd_groups(args) -> int:
    from wechatauto.db import WeChatDB

    db = WeChatDB()
    groups = db.get_groups() or []
    print(f"共 {len(groups)} 个群：")
    for g in groups:
        print(f"  {g.get('name')}（{g.get('member_count')} 人，{g.get('username')}）")
    return 0


def cmd_logs(args) -> int:
    from .qalog import QALog

    settings = load_settings_or_exit(args)
    records = QALog(settings.log_dir).tail(args.n)
    if not records:
        print("还没有问答记录")
        return 0
    for r in records:
        print(f"\n[{r.get('ts')}] {r.get('chat')} / {r.get('sender')} → {r.get('kind')}"
              f"{'（已发送）' if r.get('sent') else '（未发送）'}")
        print(f"  问：{r.get('question')}")
        print(f"  答：{r.get('answer')}")
        for hit in (r.get("hits") or [])[:2]:
            print(f"    ↳ {hit.get('score')} {hit.get('source')} › {hit.get('heading')}")
    return 0


def cmd_export_md(args) -> int:
    """把 knowledge/ 里的 docx / xlsx / pdf 导出成 md，便于版本管理或手工校对。"""
    from .knowledge import collect_files, read_document

    settings = load_settings_or_exit(args)
    setup_logging(settings)
    out_dir = Path(args.out or (settings.root / "knowledge_md"))
    out_dir.mkdir(parents=True, exist_ok=True)

    exported = 0
    for path in collect_files(settings.knowledge_dirs):
        if path.suffix.lower() in (".md", ".markdown", ".txt"):
            continue
        try:
            text = read_document(path)
        except Exception as exc:  # noqa: BLE001
            print(f"跳过 {path.name}：{exc}")
            continue
        target = out_dir / (path.stem + ".md")
        target.write_text(text, encoding="utf-8")
        print(f"{path.name} → {target.name}（{len(text)} 字）")
        exported += 1
    print(f"\n导出 {exported} 个文件到 {out_dir}")
    print("确认没问题后，可以把 knowledge/ 里的原文件换成这些 md（二选一，别重复放，否则内容会翻倍）。")
    return 0


def cmd_replies(args) -> int:
    """查看固定应答表，或测一句话会命中哪条。"""
    from .canned import CannedReplies

    settings = load_settings_or_exit(args)
    setup_logging(settings)
    path = settings.canned_path
    if not settings.canned.enabled:
        print("固定应答已在 config.toml 里关闭（[canned].enabled = false）")
        return 0
    if not path.is_file():
        print(f"还没建固定应答文件：{path}")
        return 1

    canned = CannedReplies.load(path)
    print(f"文件：{path}")
    print(f"共 {len(canned)} 条规则（顺序即优先级）")
    for i, rule in enumerate(canned.rules, 1):
        print(f"\n{i}. {rule.name}  [{rule.describe()}]")
        print(f"   → {rule.render(settings.bot.name)}")

    if args.question:
        rule = canned.match(args.question)
        print(f"\n测试：{args.question}")
        if rule:
            print(f"  命中「{rule.name}」→ {rule.render(settings.bot.name)}")
        else:
            print("  没有命中，会继续走知识库检索")
    return 0


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="微信群 AI 客服机器人（wechatauto-replica + 本地知识库）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("-c", "--config", help="配置文件路径（默认 ./config.toml）")
    parser.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="常驻运行（默认）")
    run.add_argument("--dry-run", action="store_true", help="只校验配置和知识库，不连微信")
    run.set_defaults(func=cmd_run)

    sim = sub.add_parser("sim", help="离线试答：检索 + 大模型，不碰微信")
    sim.add_argument("question", help="客户问题")
    sim.set_defaults(func=cmd_sim)

    ret = sub.add_parser("retrieve", help="只看检索结果")
    ret.add_argument("question")
    ret.add_argument("-n", "--top", type=int, default=5)
    ret.add_argument("--show-context", action="store_true", help="打印送入模型的上下文")
    ret.set_defaults(func=cmd_retrieve)

    idx = sub.add_parser("index", help="知识库加载情况")
    idx.set_defaults(func=cmd_index)

    dump = sub.add_parser("dump", help="抓取最近消息原文（排查 @ 识别）")
    dump.add_argument("--chat", help="群名；不给则遍历所有群")
    dump.add_argument("-n", "--limit", type=int, default=10)
    dump.add_argument("--raw", action="store_true", help="用 repr 显示，能看到不可见字符")
    dump.set_defaults(func=cmd_dump)

    send = sub.add_parser("send", help="直接发一条消息（测试 UI 自动化）")
    send.add_argument("text")
    send.add_argument("--to", required=True, help="群名")
    send.set_defaults(func=cmd_send)

    check = sub.add_parser("check", help="自检")
    check.add_argument("--llm", action="store_true", help="顺便测试模型连通性")
    check.set_defaults(func=cmd_check)

    groups = sub.add_parser("groups", help="列出所有群")
    groups.set_defaults(func=cmd_groups)

    logs = sub.add_parser("logs", help="看最近的问答记录")
    logs.add_argument("-n", "--n", type=int, default=10)
    logs.set_defaults(func=cmd_logs)

    replies = sub.add_parser("replies", help="查看/测试固定应答表")
    replies.add_argument("question", nargs="?", help="可选：测一句话会命中哪条")
    replies.set_defaults(func=cmd_replies)

    export_md = sub.add_parser("export-md", help="把 docx/xlsx/pdf 导出成 md")
    export_md.add_argument("-o", "--out", help="输出目录（默认 knowledge_md/）")
    export_md.set_defaults(func=cmd_export_md)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _prepare_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        # 不带子命令等价于 run
        args = parser.parse_args(["run"] + (argv or []))
    try:
        return int(args.func(args) or 0)
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n已中断")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
