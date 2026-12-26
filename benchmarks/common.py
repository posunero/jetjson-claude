"""Shared helpers for the benchmarks."""
import importlib
import sys

FUNCTIONS = {"msgspec": ("msgspec.json", "decode"), "jiter": ("jiter", "from_json"), "pydantic_core": ("pydantic_core", "from_json"), "pysimdjson": ("simdjson", "loads"), "rapidjson": ("rapidjson", "loads")}


def load_library(name):
    """The function that turns a JSON document into Python objects, or None if not installed."""
    module, attr = FUNCTIONS.get(name, (name, "loads"))
    try:
        return getattr(importlib.import_module(module), attr)
    except ImportError as e:
        print(f"skipping {name}: {e}", file=sys.stderr)


def forget():
    """For benchmarks that go through the same documents several times: do not let jetjson profit from what it has
    learned from them in the round before."""
    if "jetjson" in sys.modules:
        sys.modules["jetjson"]._core._clear_cache()


def pin_to_core(cpu):
    """Keep the benchmark on one core (on hybrid CPUs: a performance core) at high priority."""
    if sys.platform == "win32":
        import ctypes

        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        h = k.GetCurrentProcess()
        k.SetProcessAffinityMask(h, 1 << cpu)
        k.SetPriorityClass(h, 0x80)
        k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        k.SetProcessInformation(h, 4, (ctypes.c_uint32 * 3)(1, 1, 0), 12)  # no power throttling, which Windows likes for programs in the background
    elif hasattr(__import__("os"), "sched_setaffinity"):
        import os

        os.sched_setaffinity(0, {cpu})
