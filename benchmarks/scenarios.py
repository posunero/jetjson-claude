"""Benchmarks chosen to be unkind to jetjson.

Parsing one document over and over lets jetjson predict object layouts perfectly and lets every library's
branch predictor memorise the input.  Here each parse sees a different document, and jetjson starts every round
without having learned anything:

    records      same schema, different data            (an API or message stream)
    optional     same schema, fields randomly missing
    shuffled     same keys in a random order            (layouts of the records never repeat)
    new-schema   every document has keys never seen     (nothing can be learned or cached)
    id-map       objects used as maps from unique ids
    mixed        ten kinds of event interleaved at random
    floats       arrays of random numbers with 15 to 17 digits
    text         strings in many scripts, with escapes
    keep         "records", with every result kept alive
    use          "records", reading every value and building new containers from them
    change       "records", adding a new key to every record

    python benchmarks/scenarios.py [--libs jetjson,orjson,...] [--only records,keep] [--str]
"""
import argparse
import gc
import json
import os
import random
import string
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import forget, load_library, pin_to_core  # noqa: E402

R = random.Random(20261225)
WORDS = [w for w in "the of and to in is you that it he was for on are as with his they at be this have from or one had by word but not what all were we when your can said there use an each which she do how their if will up other about out many then them these so some her would make like him into time has look two more write go see number no way could people my than first water been call who oil its now find long down day did get come made may part".split()]


def word(n=8):
    return "".join(R.choices(string.ascii_lowercase, k=n))


def text(n):
    return " ".join(R.choices(WORDS, k=n))


def user():
    return {"id": R.randrange(10**9), "login": word(), "name": word(6).title() + " " + word(9).title(), "email": f"{word()}@example.com", "active": R.random() < 0.8,
            "score": round(R.uniform(0, 100), 2), "tags": [word(5) for _ in range(R.randrange(4))], "company": None if R.random() < 0.3 else word(10),
            "created_at": f"20{R.randrange(10, 26)}-0{R.randrange(1, 10)}-1{R.randrange(10)}T0{R.randrange(10)}:2{R.randrange(10)}:00Z",
            "address": {"street": f"{R.randrange(999)} {word()} St", "city": word(7).title(), "zip": str(R.randrange(10000, 99999)), "geo": {"lat": R.uniform(-90, 90), "lon": R.uniform(-180, 180)}},
            "bio": text(R.randrange(3, 25)), "followers": R.randrange(5000), "url": f"https://api.example.com/users/{word()}"}


MODES = "keep", "use", "change"  # what is done with "records"


def drop(o, p=0.25):
    return {k: drop(v, p) if type(v) is dict else v for k, v in o.items() if R.random() > p}


def shuffle(o):
    items = [(k, shuffle(v) if type(v) is dict else v) for k, v in o.items()]
    R.shuffle(items)
    return dict(items)


def rename(o):
    return {word(R.randrange(4, 14)): rename(v) if type(v) is dict else v for v in o.values()}


EVENTS = [[word(R.randrange(3, 12)) for _ in range(R.randrange(3, 14))] for _ in range(10)]


def event():
    kind = R.randrange(10)
    return {"type": f"event{kind}", **{k: R.choice([R.randrange(10**6), word(), True, None, R.random()]) for k in EVENTS[kind]}}


SCRIPTS = ["Привет мир ", "日本語のテキスト、漢字。", "café déjà vu Übermaß ", "مرحبا بالعالم ", "plain ascii words ", "emoji 😀🎉 mixed ", 'quotes "and" \\slashes\\\n\ttabs ']

GENERATORS = {
    "records": lambda: [user() for _ in range(20)],
    "optional": lambda: [drop(user()) for _ in range(20)],
    "shuffled": lambda: [shuffle(user()) for _ in range(20)],
    "new-schema": lambda: rename(user()),
    "id-map": lambda: {str(R.randrange(10**11)): {"n": i, "v": word()} for i in range(100)},
    "mixed": lambda: [event() for _ in range(50)],
    "floats": lambda: [[R.uniform(-180, 180) for _ in range(3)] for _ in range(100)],
    "text": lambda: [{"id": i, "body": "".join(R.choices(SCRIPTS, k=R.randrange(1, 8)))} for i in range(40)],
}


def use(o):
    """What a program might do: look at every value and put it into new containers."""
    out = []
    for u in o:
        a = u["address"]
        geo = a["geo"]
        out.append({"id": u["id"], "who": (u["name"], u["email"], u["login"]), "at": [geo["lat"], geo["lon"]], "where": (a["street"], a["city"], a["zip"]), "tags": list(u["tags"]),
                    "n": len(u["bio"]) + u["followers"], "good": u["active"] and u["score"] > 50, "rest": [u["company"], u["created_at"], u["url"]]})
    return out


def change(o):
    for u in o:
        u["seen"] = True


def run(fn, docs, mode):
    pc = time.perf_counter_ns
    forget()
    if mode == "keep":
        kept = []
        t = pc()
        for d in docs:
            kept.append(fn(d))
        return pc() - t
    if mode in ("use", "change"):
        then = use if mode == "use" else change
        t = pc()
        for d in docs:
            then(fn(d))
        return pc() - t
    t = pc()
    for d in docs:
        fn(d)
    return pc() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--libs", default="jetjson,braced,orjson,ssrjson,fastsimdjson,jiter,msgspec,json")
    ap.add_argument("--only")
    ap.add_argument("--docs", type=int, default=600, help="different documents per scenario")
    ap.add_argument("--seconds", type=float, default=0.8, help="time per scenario and library")
    ap.add_argument("--str", action="store_true", help="parse str instead of bytes")
    ap.add_argument("--pretty", action="store_true", help="indented documents")
    ap.add_argument("--nogc", action="store_true")
    ap.add_argument("--cpu", type=int, default=4)
    a = ap.parse_args()
    pin_to_core(a.cpu)
    fns = {n: f for n in a.libs.split(",") if (f := load_library(n))}
    if a.str:
        for n, fn in fns.items():
            try:
                fn("[]")
            except TypeError:  # takes bytes only
                fns[n] = lambda d, fn=fn: fn(d.encode())
    if a.nogc:
        gc.disable()
    names = a.only.split(",") if a.only else [*GENERATORS, *MODES]
    print(f"Python {sys.version.split()[0]}, {'str' if a.str else 'bytes'}, gc {'off' if a.nogc else 'on'}; best MB/s, higher is better")
    print(f"{'':12}{'avg bytes':>10}" + "".join(f"{n[:9]:>10}" for n in fns) + "   jetjson vs best rival")
    for name in names:
        make = GENERATORS.get(name, GENERATORS["records"])
        count = a.docs * 12 if name == "new-schema" else a.docs  # small documents: more of them
        docs = [json.dumps(make(), ensure_ascii=False, separators=None if a.pretty else (",", ":"), indent=2 if a.pretty else None) for _ in range(count)]
        size = sum(len(d.encode()) for d in docs)
        docs = [d.encode() for d in docs]
        if a.str:  # new objects for every run: some libraries cache UTF-8 inside a str, which would hide its cost
            fresh = lambda: [str(d, "utf-8") for d in docs]
        else:
            fresh = lambda: docs
        for fn in fns.values():
            assert all(fn(d) == json.loads(d) for d in fresh()[:20])
        best = dict.fromkeys(fns, 1e18)
        end = time.time() + a.seconds * len(fns)
        rounds = 0
        while time.time() < end or rounds < 3:
            for n in R.sample(list(fns), len(fns)):
                best[n] = min(best[n], run(fns[n], fresh(), name))
            rounds += 1
        rate = {n: size / t * 1000 for n, t in best.items()}
        rivals = [v for n, v in rate.items() if n != "jetjson"]
        verdict = f"{rate['jetjson'] / max(rivals):10.2f}x" if "jetjson" in rate and rivals else ""
        print(f"{name:12}{size // len(docs):>10}" + "".join(f"{v:10.0f}" for v in rate.values()) + verdict, flush=True)
