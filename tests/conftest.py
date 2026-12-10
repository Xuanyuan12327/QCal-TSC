"""pytest 的公共环境。

`src/` 里的模块互相用裸名 import（`from metrics import ...`），
所以测试进程必须先把 `src/` 放进 `sys.path`——这与
`scripts/*.py` 顶部的做法一致。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
