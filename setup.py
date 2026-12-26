"""pip install . compiles jetjson with your C compiler.

With JETJSON_ZIG=1 in the environment it uses the Clang in the PyPI package ziglang instead (Windows only).  That needs
no other compiler and makes jetjson a little faster than Microsoft's does:

    pip install ziglang setuptools
    set JETJSON_ZIG=1             (in PowerShell: $env:JETJSON_ZIG = 1)
    pip wheel --no-build-isolation --no-deps .

JETJSON_CFLAGS can hold more flags for the compiler, for instance -DJETJSON_GUARD.
"""
import os
import subprocess
import sys
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

if not ((3, 14, 5) <= sys.version_info < (3, 16)) or sys.implementation.name != "cpython":
    sys.exit("jetjson supports CPython 3.14 (from 3.14.5 on) and 3.15 only")
if sysconfig.get_config_var("Py_GIL_DISABLED"):
    sys.exit("jetjson does not support free-threaded builds of CPython")

MORE = os.environ.get("JETJSON_CFLAGS", "").split()
FLAGS = ["-O3", "-DNDEBUG", "-mavx2", "-mbmi", "-mbmi2", "-mlzcnt", "-mpopcnt", "-fwrapv", "-fno-strict-aliasing", *MORE]


class BuildExt(build_ext):
    def build_extension(self, ext):
        self.force = True       # what is in build/ can be for another version of Python, or made with other flags
        if os.environ.get("JETJSON_ZIG"):
            return self.build_with_zig(ext)
        if self.compiler.compiler_type == "msvc":
            ext.extra_compile_args = ["/O2", "/std:c11", "/arch:AVX2", "/GS-", "/DNDEBUG", *MORE]
        else:
            ext.extra_compile_args = FLAGS
        super().build_extension(ext)

    def build_with_zig(self, ext):
        if sys.platform != "win32":
            sys.exit("JETJSON_ZIG is for Windows; elsewhere use CC=clang")
        target = self.get_ext_fullpath(ext.name)
        temporary = os.path.join(self.build_temp, os.path.basename(target))  # the linker leaves other files next to it
        os.makedirs(self.build_temp, exist_ok=True)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        include = sysconfig.get_path("include")
        subprocess.run([sys.executable, "-m", "ziglang", "cc", "-target", "x86_64-windows-gnu", "-shared", "-s", *FLAGS, *ext.sources, "-o", temporary, f"-I{include}", *(f"-I{d}" for d in ext.include_dirs),
                        f"-L{os.path.join(sys.base_prefix, 'libs')}", "-lpython%d%d" % sys.version_info[:2]], check=True)
        self.copy_file(temporary, target)


setup(
    ext_modules=[
        Extension(
            "jetjson._core",
            ["src/jetjson/_core.c"],
            depends=["src/jetjson/_pow5.h"],
            include_dirs=[os.path.join(sysconfig.get_path("include"), "internal")],
        )
    ],
    cmdclass={"build_ext": BuildExt},
)
