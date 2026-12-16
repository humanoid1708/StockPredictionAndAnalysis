"""Compile the C++ backtester into a Python extension module.

* Linux/macOS (and CI): uses the system ``c++`` compiler.
* Windows without MSVC: uses the Zig toolchain shipped as a pip wheel (``pip install ziglang``),
  which cross-compiles a native x86_64 .pyd that links against the CPython import library.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pybind11

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "quantnews" / "backtest" / "cpp" / "backtester.cpp"
OUT_DIR = ROOT / "src" / "quantnews" / "backtest"


def main() -> None:
    ext = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if os.name == "nt" else ".so")
    out = OUT_DIR / f"_backtester{ext}"
    inc = [f"-I{pybind11.get_include()}", f"-I{sysconfig.get_paths()['include']}"]
    flags = ["-O3", "-shared", "-std=c++17", "-fvisibility=hidden"]
    if platform.system() == "Windows":
        libdir = Path(sys.base_prefix) / "libs"
        pylib = f"python{sys.version_info.major}{sys.version_info.minor}"
        cmd = [sys.executable, "-m", "ziglang", "c++", "-target", "x86_64-windows-gnu", *flags, *inc, str(SRC),
               f"-L{libdir}", f"-l{pylib}", "-o", str(out)]
    else:
        cxx = os.environ.get("CXX") or shutil.which("c++") or "g++"
        extra = ["-undefined", "dynamic_lookup"] if platform.system() == "Darwin" else []
        cmd = [cxx, *flags, "-fPIC", *inc, str(SRC), *extra, "-o", str(out)]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"built {out}")


if __name__ == "__main__":
    main()
