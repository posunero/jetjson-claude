"""One kind of data at a time, to find weak spots.  Each measurement cycles through 40 different documents.

    python benchmarks/micro.py [--libs jetjson,orjson,...] [--only ints_small,wide_dict]
"""
import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_library, pin_to_core  # noqa: E402

R = random.Random(7)
LETTERS = "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
word = lambda a, b: "".join(R.choices(LETTERS, k=R.randrange(a, b)))
wide = lambda a, b, alphabet: "".join(R.choices(alphabet, k=R.randrange(a, b)))


def nested(depth):
    o = 1
    for i in range(depth):
        o = [o] if i % 2 else {"child": o}
    return o


KINDS = {
    "tiny_doc": lambda: {"id": R.randrange(1000), "ok": True},
    "small_dicts": lambda: [{"x": R.randrange(100), "y": R.randrange(100)} for _ in range(500)],
    "wide_dict": lambda: {word(4, 16) + str(i): i for i in range(2000)},
    "deep_nesting": lambda: [nested(R.randrange(40, 60)) for _ in range(20)],
    "empty": lambda: [R.choice([[], {}, ""]) for _ in range(1500)],
    "ints_small": lambda: [R.randrange(1000) for _ in range(2000)],
    "ints_medium": lambda: [R.randrange(10 ** R.randrange(4, 10)) for _ in range(1500)],
    "ints_large": lambda: [R.randrange(10**17, 10**18) for _ in range(1000)],
    "ints_huge": lambda: [R.randrange(10**40) for _ in range(300)],
    "floats": lambda: [R.random() * 1000 for _ in range(1000)],
    "floats_short": lambda: [round(R.random() * 1000, 2) for _ in range(1500)],
    "floats_exponent": lambda: [R.random() * 10.0 ** R.randrange(-300, 300) for _ in range(800)],
    "num_lists": lambda: [[R.randrange(100), R.randrange(100), R.randrange(100)] for _ in range(600)],
    "bools_nulls": lambda: [R.choice([True, False, None]) for _ in range(2500)],
    "str_short": lambda: [word(1, 16) for _ in range(1200)],
    "str_medium": lambda: [word(16, 64) for _ in range(500)],
    "str_long": lambda: [word(500, 3000) for _ in range(12)],
    "str_latin": lambda: [wide(10, 80, LETTERS + "éüßñçà") for _ in range(300)],
    "str_cyrillic": lambda: [wide(10, 80, "абвгдежзиклмнопрст   ") for _ in range(200)],
    "str_cjk": lambda: [wide(10, 80, "日本語中文字漢かなテキスト、。") for _ in range(150)],
    "str_emoji": lambda: [wide(10, 60, LETTERS + "😀🎉🚀❤") for _ in range(200)],
    "str_escapes": lambda: [wide(10, 80, LETTERS + '\n\t"\\') for _ in range(300)],
    "str_unicode_esc": lambda: json.dumps([wide(10, 60, "абвгдежз日本語 ") for _ in range(120)]),  # \\uXXXX, as json.dumps writes it
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--libs", default="jetjson,braced,orjson,ssrjson,fastsimdjson,jiter,msgspec")
    ap.add_argument("--only")
    ap.add_argument("--seconds", type=float, default=0.35)
    ap.add_argument("--cpu", type=int, default=4)
    a = ap.parse_args()
    pin_to_core(a.cpu)
    fns = {n: f for n in a.libs.split(",") if (f := load_library(n))}
    if len(fns) < 2:
        sys.exit("install other libraries to compare with: pip install braced orjson ssrjson fastsimdjson jiter msgspec")
    print(f"Python {sys.version.split()[0]}; best MB/s\n{'':16}" + "".join(f"{n[:9]:>10}" for n in fns) + "   vs orjson   vs best rival")
    logs, pc = [], time.perf_counter_ns
    for kind in a.only.split(",") if a.only else KINDS:
        docs = []
        for _ in range(40):
            o = KINDS[kind]()
            docs.append((o if type(o) is str else json.dumps(o, ensure_ascii=False, separators=(",", ":"))).encode())
        size, best = sum(map(len, docs)), dict.fromkeys(fns, 1e18)
        reps = max(1, 1_000_000 // size)
        for fn in fns.values():
            assert kind == "ints_huge" or all(fn(d) == json.loads(d) for d in docs[:3])
        end, rounds = time.time() + a.seconds * len(fns), 0
        while time.time() < end or rounds < 4:
            for n in R.sample(list(fns), len(fns)):
                fn, t = fns[n], pc()
                for _ in range(reps):
                    for d in docs:
                        fn(d)
                best[n] = min(best[n], (pc() - t) / reps)
            rounds += 1
        rate = {n: size / t * 1000 for n, t in best.items()}
        rivals = max(v for n, v in rate.items() if n != "jetjson")
        logs.append((rate["jetjson"] / rate.get("orjson", rivals), rate["jetjson"] / rivals))
        print(f"{kind:16}" + "".join(f"{v:10.0f}" for v in rate.values()) + f"{logs[-1][0]:11.2f}x{logs[-1][1]:14.2f}x" + ("   <--" if logs[-1][1] < 1.1 else ""), flush=True)
    print(f"{'geometric mean':16}" + " " * 10 * len(fns) + "".join(f"{math.exp(sum(math.log(x[i]) for x in logs) / len(logs)):{11 + 3 * i}.2f}x" for i in (0, 1)))
