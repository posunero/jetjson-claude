"""What JSON is used for in practice, one kind of document at a time.

    python benchmarks/kinds.py [--libs jetjson,orjson,...] [--only urls,html] [--str]

Every kind is made up at random, about 300 KB of different documents (or two documents if they are larger).  All
libraries take turns in random order; the time of each is the mean of its fastest eighth of the turns, which includes
freeing the results.  jetjson starts every turn without having learned anything.
"""
import argparse
import base64
import json
import math
import os
import random
import statistics
import string
import sys
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import forget, load_library, pin_to_core  # noqa: E402
from scenarios import text, user  # noqa: E402

R = random.Random(20261225)
RUSSIAN = "абвгдежзийклмнопрстуфхцчшщыэюя"
JAPANESE = "日本語漢字東京大阪名前住所電話番号会社製品価格数量注文のにはをがでともしたるい、。"
KOREAN = "안녕하세요세계한국어문장입니다그리고우리는"


def word(n=8, letters=string.ascii_lowercase):
    return "".join(R.choices(letters, k=R.randint(max(2, n - 4), n + 4)))


def words(n, length=6, letters=string.ascii_lowercase, sep=" "):
    return sep.join(word(length, letters) for _ in range(n))


def prose(n, length=6, letters=string.ascii_lowercase, sep=" "):
    """Words in lines of 5 to 15, now and then with something in quotation marks."""
    out = []
    while n > 0:
        line = [word(length, letters) for _ in range(min(n, R.randint(5, 15)))]
        n -= len(line)
        if R.random() < 0.15:
            line[0] = f'"{line[0]}'
            line[-1] += '"'
        out.append(sep.join(line))
    return "\n".join(out)


def typeset(n):
    """English prose as chatbots and word processors write it: with curly quotes and dashes here and there."""
    return " ".join(w + R.choice(["’s", " —", "…"]) if R.random() < 0.02 else w for w in prose(n).split(" "))


def many(n, make):
    return [make() for _ in range(n)]


def url():
    return f"https://{word()}.example.com/{words(R.randint(1, 5), sep='/')}?id={R.randrange(10**6)}"


def russian_user():
    return {"имя": word(6, RUSSIAN), "фамилия": word(8, RUSSIAN), "возраст": R.randrange(90), "город": word(8, RUSSIAN), "активен": R.random() < 0.5, "баланс": round(R.random() * 1000, 2)}


def source_code():
    lines = 'if x == "%s":', "return self.%s(a, b)", "# %s", "for i in range(len(%s)):", "print('%s')"
    return "\n".join("    " * R.randrange(3) + R.choice(lines) % word() for _ in range(R.randint(3, 30)))


def html():
    tags = '<div class="%s">', '<a href="https://example.com/%s">', "<p>%s</p>\n", "<!-- %s --></div>"
    return "".join(R.choice(tags) % word() for _ in range(R.randint(3, 30)))


def post(body):
    return {"id": R.randrange(10**6), "text": body}


def chat():
    return {"model": "x", "messages": many(8, lambda: {"role": R.choice(["user", "assistant"]), "content": "\n\n".join(text(R.randint(5, 60)) for _ in range(R.randint(1, 6)))})}


def book_orders():
    return {side: many(100, lambda: [f"{R.uniform(1, 90000):.2f}", f"{R.random() * 10:.8f}"]) for side in ("bids", "asks")}


def query():
    repo = lambda: {"__typename": "Repo", "name": word(), "stars": R.randrange(5000)}
    return {"data": {"nodes": many(20, lambda: {"__typename": "User", "id": word(12), "edges": {"nodes": many(3, repo)}})}}


def compact(o, **options):
    return json.dumps(o, **{"separators": (",", ":"), **options})


def raw(o):
    return compact(o, ensure_ascii=False)


KINDS = {
    # layout and spelling
    "json.dumps style": lambda: json.dumps(many(20, user)),
    "indent 4": lambda: json.dumps(many(20, user), indent=4),
    "indent CR LF": lambda: json.dumps(many(20, user), indent=2).replace("\n", "\r\n"),
    "indent tab": lambda: json.dumps(many(20, user), indent="\t"),
    "log line": lambda: compact({"ts": "2026-12-25T10:00:00.000Z", "level": R.choice(["info", "warn"]), "msg": text(8), "ctx": {"req": word(16), "ms": R.random() * 100, "status": R.choice([200, 404])}}),
    "graphql": lambda: compact(query()),
    "one key": lambda: compact(many(200, lambda: {"id": R.randrange(10**6)})),
    "flags": lambda: compact(many(100, lambda: {"a": R.random() < 0.5, "b": None, "c": R.random() < 0.1, "d": True, "e": False})),
    "russian keys": lambda: raw(many(30, russian_user)),
    "russian keys \\u": lambda: compact(many(30, russian_user)),
    # text
    "urls": lambda: compact(many(80, url)),
    "urls PHP style": lambda: compact(many(80, url)).replace("/", "\\/"),
    "windows paths": lambda: compact(many(80, lambda: "C:\\Users\\" + words(R.randint(2, 7), sep="\\") + ".txt")),
    "source code": lambda: compact(many(8, lambda: {"path": word(), "content": source_code()})),
    "html": lambda: compact(many(8, lambda: post(html()))),
    "chat": lambda: compact(chat()),
    "french": lambda: raw(many(20, lambda: post(words(R.randint(5, 40), letters="eeeeaaaiiissnnrrttlouudcmpbfghéèàç")))),
    "russian": lambda: raw(many(20, lambda: post(words(R.randint(5, 40), letters=RUSSIAN)))),
    "russian \\u": lambda: compact(many(20, lambda: post(words(R.randint(5, 40), letters=RUSSIAN)))),
    "japanese": lambda: raw(many(20, lambda: post(words(R.randint(1, 5), 30, JAPANESE, R.choice(["\n", " 2026 ", " Claude "]))))),
    "japanese \\u": lambda: compact(many(20, lambda: post(words(R.randint(1, 5), 30, JAPANESE, " ")))),
    "korean": lambda: raw(many(20, lambda: post(words(R.randint(5, 40), 4, KOREAN)))),
    "emoji": lambda: raw(many(20, lambda: post(words(R.randint(5, 40), letters=string.ascii_lowercase * 2 + "😀🎉👍")))),
    "messages one emoji": lambda: raw(many(20, lambda: post(words(R.randint(20, 300)) + " 🎉"))),
    "article english": lambda: raw(post(prose(1500))),
    "article typeset": lambda: raw(post(typeset(1500))),
    "article russian": lambda: raw(post(prose(1500, letters=RUSSIAN))),
    "article japanese": lambda: raw(post(prose(1500, 5, JAPANESE, ""))),
    "book english": lambda: raw(post(prose(330_000))),
    "book typeset": lambda: raw(post(typeset(330_000))),
    "book russian": lambda: raw(post(prose(250_000, letters=RUSSIAN))),
    "book japanese": lambda: raw(post(prose(200_000, 5, JAPANESE, ""))),
    "one line english": lambda: raw(post(words(1500))),
    "one line one é": lambda: raw(post(words(1500) + " é")),
    "one line russian": lambda: raw(post(words(1500, letters=RUSSIAN))),
    "one line japanese": lambda: raw(post(words(1500, 5, JAPANESE, ""))),
    "base64 10 KB": lambda: compact({"data": base64.b64encode(R.randbytes(7_500)).decode()}),
    "base64 1 MB": lambda: compact({"data": base64.b64encode(R.randbytes(750_000)).decode()}),
    "uuids": lambda: compact(many(100, lambda: str(uuid.UUID(int=R.getrandbits(128))))),
    "dates": lambda: compact(many(100, lambda: f"2026-{R.randrange(1, 13):02}-{R.randrange(1, 29):02}T{R.randrange(24):02}:{R.randrange(60):02}:{R.randrange(60):02}.{R.randrange(1000):03}Z")),
    "numbers as strings": lambda: compact(many(200, lambda: str(R.randrange(10**9)))),
    # numbers
    "order book": lambda: compact(book_orders()),
    "embedding": lambda: compact(many(1024, lambda: round(R.gauss(0, 0.05), 8))),
    "token ids": lambda: compact(many(2000, lambda: min(int(R.expovariate(1 / 9000)), 200_000))),
    "pixels": lambda: compact(many(28, lambda: many(28, lambda: R.randrange(256)))),
    "geojson": lambda: compact({"type": "Polygon", "coordinates": [many(200, lambda: [round(R.uniform(-180, 180), 6), round(R.uniform(-90, 90), 6)])]}),
    "time series": lambda: compact(many(200, lambda: [1_700_000_000_000 + R.randrange(10**11), round(R.uniform(1, 500), 2), R.randrange(10**6)])),
    "columns": lambda: compact({c: many(100, lambda: R.choice([None, R.randrange(1000), R.random()])) for c in "abcd"}),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--libs", default="jetjson,braced,orjson,ssrjson,fastsimdjson,jiter,msgspec")
    ap.add_argument("--only")
    ap.add_argument("--str", action="store_true", help="parse str instead of bytes")
    ap.add_argument("--seconds", type=float, default=0.4, help="time per kind and library")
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
    print(f"Python {sys.version.split()[0]}, {'str' if a.str else 'bytes'}; MB/s, higher is better")
    print(f"{'':20}" + "".join(f"{n[:9]:>10}" for n in fns) + "   jetjson vs best rival")
    leads, pc = [], time.perf_counter_ns
    for kind in a.only.split(",") if a.only else KINDS:
        docs, size = [], 0
        while size < 300_000 or len(docs) < 2:
            docs.append(KINDS[kind]().encode())
            size += len(docs[-1])
        want = json.loads(docs[0])
        for n, fn in fns.items():
            assert fn(docs[0].decode() if a.str else docs[0]) == want, f"{n} returns something else for {kind}"
        times = {n: [] for n in fns}
        end = time.time() + a.seconds * len(fns)
        while time.time() < end or len(times["jetjson" if "jetjson" in times else next(iter(times))]) < 9:
            for n in R.sample(list(fns), len(fns)):
                batch = [str(d, "utf-8") for d in docs] if a.str else docs  # new ones: some libraries cache the UTF-8 form inside a str
                forget()
                fn, t = fns[n], pc()
                for d in batch:
                    fn(d)
                times[n].append(pc() - t)
        rate = {n: size / statistics.mean(sorted(t)[: max(1, len(t) // 8)]) * 1000 for n, t in times.items()}
        rivals = [v for n, v in rate.items() if n != "jetjson"]
        verdict = ""
        if "jetjson" in rate and rivals:
            leads.append(rate["jetjson"] / max(rivals))
            verdict = f"{leads[-1]:12.2f}x"
        print(f"{kind:20}" + "".join(f"{v:10.0f}" for v in rate.values()) + verdict, flush=True)
    if len(leads) > 1:
        print(f"jetjson was the fastest on {sum(x > 1 for x in leads)} of {len(leads)} kinds; its lead was {min(leads):.2f}x at least, {math.exp(sum(map(math.log, leads)) / len(leads)):.2f}x in the geometric mean, {max(leads):.2f}x at most")
