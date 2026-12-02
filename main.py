"""项目入口：python main.py 常驻运行，其它子命令见 README。"""
from __future__ import annotations

import sys

from bot.cli import main

if __name__ == "__main__":
    sys.exit(main())
