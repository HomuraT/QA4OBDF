"""Pytest 引导：保证本地 API 配置存在。

``src/config/api_and_models.py`` 含真实凭据，已被 git 忽略。fresh clone / CI
上没有这个文件时，从 ``api_and_models.py.sample`` 复制一份占位配置，使依赖该模块
的测试仍可正常 import 与运行。本地已有真实配置时不覆盖。
"""

from __future__ import annotations

import shutil
from pathlib import Path

_CONFIG_PATH = Path(__file__).parent / "src" / "config" / "api_and_models.py"
_SAMPLE_PATH = _CONFIG_PATH.parent / (_CONFIG_PATH.name + ".sample")

if not _CONFIG_PATH.exists() and _SAMPLE_PATH.exists():
    shutil.copyfile(_SAMPLE_PATH, _CONFIG_PATH)
