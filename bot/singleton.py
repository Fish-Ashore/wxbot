"""单实例保护：防止开两个机器人同时回消息（客户会收到双份）。

Windows 用命名互斥体（进程退出自动释放，不怕上次崩溃留垃圾文件）；
非 Windows 退化成锁文件实现，方便在别的系统上跑测试。
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional

MUTEX_NAME = "wxauto_cs_bot_singleton"


class SingleInstance:
    """用法：

        inst = SingleInstance()
        if not inst.acquire():
            print("已有实例在运行")
            raise SystemExit(1)
        ...
        inst.release()
    """

    def __init__(self, name: str = MUTEX_NAME):
        self.name = name
        self._handle = None
        self._lock_path: Optional[Path] = None
        self._lock_file = None

    def acquire(self) -> bool:
        if os.name == "nt":
            return self._acquire_windows()
        return self._acquire_file()

    def release(self) -> None:
        if self._handle is not None:
            try:
                import ctypes

                ctypes.windll.kernel32.ReleaseMutex(self._handle)
                ctypes.windll.kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None
        if self._lock_file is not None:
            try:
                self._lock_file.close()
            except Exception:
                pass
            self._lock_file = None

    # -- Windows ---------------------------------------------------------

    def _acquire_windows(self) -> bool:
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.windll.kernel32
            kernel32.CreateMutexW.restype = wintypes.HANDLE
            kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL,
                                              wintypes.LPCWSTR]
            handle = kernel32.CreateMutexW(None, False, f"Local\\{self.name}")
            if not handle:
                return True  # 创建失败就放行，不能因为保护机制让机器人起不来
            if kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
                kernel32.CloseHandle(handle)
                return False
            self._handle = handle
            return True
        except Exception:
            return True

    # -- 其它平台 ---------------------------------------------------------

    def _acquire_file(self) -> bool:
        path = Path(tempfile.gettempdir()) / f"{self.name}.lock"
        self._lock_path = path
        try:
            f = open(path, "a+")
            try:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except Exception:
                f.close()
                return True
            self._lock_file = f
            return True
        except OSError:
            return True
