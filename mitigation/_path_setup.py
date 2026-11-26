# Modified by Cursor: add detection package to sys.path for mitigation scripts.

from __future__ import annotations

import sys
from pathlib import Path

_DETECTION_DIR = Path(__file__).resolve().parent.parent / "detection"
if _DETECTION_DIR.is_dir() and str(_DETECTION_DIR) not in sys.path:
    sys.path.insert(0, str(_DETECTION_DIR))