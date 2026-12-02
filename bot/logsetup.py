"""日志配置。

wechatauto 在导入时会清空根日志处理器并换成自己的格式，所以机器人连上微信
之后必须重新挂一次，否则文件日志（logs/bot.log）会一直是空的。
"""
from __future__ import annotations

import logging
import logging.handlers
import sys
from typing import Optional

from .settings import Settings

_CONSOLE_FMT = "%(asctime)s %(levelname)-7s %(name)-18s | %(message)s"
_FILE_FMT = "%(asctime)s %(levelname)-7s %(threadName)s %(name)s | %(message)s"
_TIME_FMT = "%m-%d %H:%M:%S"
_FILE_TIME_FMT = "%Y-%m-%d %H:%M:%S"
_MARK = "_wxcs_handler"

log = logging.getLogger(__name__)


def _mark(handler: logging.Handler) -> logging.Handler:
    setattr(handler, _MARK, True)
    return handler


def _ours(handler: logging.Handler) -> bool:
    return bool(getattr(handler, _MARK, False))


def setup_logging(settings: Settings, verbose: bool = False) -> None:
    """安装控制台 + 文件日志处理器（可重复调用）。"""
    level = logging.DEBUG if verbose else getattr(logging, settings.logging.level, logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    console = logging.StreamHandler(stream=sys.stdout)
    console.setFormatter(logging.Formatter(_CONSOLE_FMT, _TIME_FMT))
    console.setLevel(level)
    root.addHandler(_mark(console))

    try:
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.TimedRotatingFileHandler(
            settings.log_dir / "bot.log", when="midnight", backupCount=7, encoding="utf-8"
        )
        file_handler.setFormatter(logging.Formatter(_FILE_FMT, _FILE_TIME_FMT))
        file_handler.setLevel(level)
        root.addHandler(_mark(file_handler))
    except OSError as exc:
        log.warning("日志文件不可写（%s），仅输出到控制台", exc)

    # 第三方库的噪音日志压掉
    for noisy in ("wechatauto", "uiautomation", "comtypes", "PIL", "urllib3", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def reinstall(settings: Settings, verbose: bool = False) -> None:
    """如果处理器被第三方库清掉了，重新挂自己的。"""
    root = logging.getLogger()
    if any(_ours(h) for h in root.handlers):
        return
    setup_logging(settings, verbose)


def silence_wechatauto_side_effects() -> None:
    """关掉 wechatauto 在项目目录里建 wechatauto_logs/ 的行为。"""
    try:
        from wechatauto.param import WxParam

        WxParam.ENABLE_FILE_LOGGER = False
    except Exception:
        pass
