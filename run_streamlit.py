"""启动 Streamlit 界面，并把 Streamlit 的用户配置放到项目内。

部分受限终端/沙箱不允许向 ``C:\\Users\\<name>\\.streamlit`` 写入。
Streamlit 首次运行会弹邮箱提示并尝试写 ``credentials.toml``，从而报
``WinError 5``。本脚本通过设置 USERPROFILE/HOME 为项目内的
``.streamlit_home`` 来避开这个问题，同时禁用首次邮箱提示和统计上报。

用法：
    python run_streamlit.py
    python run_streamlit.py --server.port 8502
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> int:
    home = PROJECT_ROOT / ".streamlit_home"
    home.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["USERPROFILE"] = str(home)
    env["HOME"] = str(home)
    env.setdefault("PYTHONUTF8", "1")
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(PROJECT_ROOT / "app" / "streamlit_app.py"),
        "--server.showEmailPrompt",
        "false",
        "--browser.gatherUsageStats",
        "false",
        *sys.argv[1:],
    ]
    return subprocess.call(command, cwd=str(PROJECT_ROOT), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
