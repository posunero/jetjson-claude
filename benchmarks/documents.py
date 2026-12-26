"""Compare JSON parsers on files of your own.

    python benchmarks/documents.py FILE [FILE ...] [--libs jetjson,orjson,...] [--str] [--nogc] [--cold]

All libraries take turns in short slices on one core, in random order, so that changes in clock speed and
background noise hit all of them alike.  The time includes freeing the result.  Reported are the best and the
median time.  The libraries get the files as bytes, or with --str as str.  --nogc turns the garbage collector off,
--cold makes jetjson forget what it has learned before every single document.
"""
import argparse
import gc
import glob
import json
import math
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_library, pin_to_core  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--libs", default="jetjson,braced,orjson,ssrjson,fastsimdjson,jiter,msgspec,json")
    ap.add_argument("--seconds", type=float, default=0.5, help="time per file and library")
    ap.add_argument("--str", action="store_true")
    ap.add_argument("--nogc", action="store_true")
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--cpu", type=int, default=4)
    a = ap.parse_args()
    pin_to_core(a.cpu)
    fns = {n: f for n in a.libs.split(",") if (f := load_library(n))}
    if a.str:
        for n, fn in fns.items():
            try:
                fn("0")
            except TypeError:  # takes bytes only
                fns[n] = lambda d, fn=fn: fn(d.encode())
    if a.nogc:
        gc.disable()
    forget = None
    if a.cold:
        from jetjson._core import _clear_cache as forget
    pc = time.perf_counter_ns
    print(f"Python {sys.version.split()[0]}, {'str' if a.str else 'bytes'}, gc {'off' if a.nogc else 'on'}{', cold' if a.cold else ''}; microseconds, best (median)")
    print(f"{'':24}{'bytes':>10}" + "".join(f"{n:>18}" for n in fns) + "   vs best rival")
    ratios = []
    for name in [f for pattern in a.files for f in sorted(glob.glob(pattern)) or [pattern]]:
        try:
            with open(name, "rb") as f:
                data = f.read()
            want = json.loads(data)
        except (OSError, ValueError) as e:
            print(f"{name}: {e}")
            continue
        size = len(data)
        new = (lambda: str(data, "utf-8")) if a.str else lambda: data  # new ones: some libraries cache the UTF-8 form inside a str
        todo = []
        for n, fn in fns.items():
            try:
                same = fn(new()) == want
            except ValueError:
                same = False
            if same:
                todo.append(n)
            else:
                print(f"{n} returns something else for {name}, or an error, and is left out")
        del want
        times = {n: [] for n in todo}
        spent = dict.fromkeys(todo, 0)
        while todo:
            random.shuffle(todo)
            for n in todo:
                fn, d = fns[n], new()
                t = pc()
                fn(d)
                one = pc() - t
                reps = 1 if a.cold else max(1, 4_000_000 // max(one, 1))
                if a.str:  # not more than fit into the caches, and the same for all libraries
                    reps = max(1, min(reps, 1_000_000 // size))
                batch = [new() for _ in range(reps)]
                if a.cold:
                    forget()
                t = pc()
                for d in batch:
                    fn(d)
                t = pc() - t
                del batch, d
                times[n].append(t / reps / 1000)
                spent[n] += t + one
            todo = [n for n in todo if spent[n] < a.seconds * 1e9 or len(times[n]) < 5]
        best = {n: min(t) for n, t in times.items()}
        rival = min((t for n, t in best.items() if n != "jetjson"), default=None)
        verdict = f"{rival / best['jetjson']:12.2f}x" if rival and "jetjson" in best else ""
        if verdict:
            ratios.append(rival / best["jetjson"])
        shown = (f"{best[n]:9.{4 if best[n] < 10 else 1}f} ({statistics.median(times[n]):.4g})" if n in best else "-" for n in fns)
        print(f"{os.path.basename(name)[:24]:24}{size:>10}" + "".join(x.rjust(18) for x in shown) + verdict, flush=True)
    if len(ratios) > 1:
        print(f"geometric mean of jetjson's lead over the best rival: {math.exp(sum(map(math.log, ratios)) / len(ratios)):.2f}x")
