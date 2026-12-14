"""Checkout shim so that ``python.exe -m ddj_workbench.cli ...`` works from the repository
root without installing the package. It only redirects the package path to ``src/``."""
from pathlib import Path as _Path

_src = _Path(__file__).resolve().parent.parent / "src" / "ddj_workbench"
__path__ = [str(_src)]
__version__ = "0.1.0"
