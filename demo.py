"""Chạy demo giao diện: python demo.py"""
import sys
from importlib.util import find_spec
from pathlib import Path

REQUIRED = ("numpy", "matplotlib", "PySide6")

missing = [name for name in REQUIRED if find_spec(name) is None]
if missing:
    sys.exit(f"Thiếu thư viện: {', '.join(missing)}. Cài đặt bằng lệnh: pip install -r requirements.txt")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gui.tab_astar import main

if __name__ == "__main__":
    main()
