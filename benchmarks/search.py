"""Look for documents that another library parses faster.

    python benchmarks/search.py [--shapes 200] [--seed 1] [--libs jetjson,braced,orjson,...]

Makes up document shapes at random (how many keys, how regular the objects are, kinds of values, alphabets,
spacing, size, str or bytes) and documents of each shape until there are 700 KB of them (a single one if it is that
large, 3,000 at most), and times all libraries on them.  Prints the shapes on which the first library did worst.
"""
import argparse
import json
import random
import statistics
import string
import sys
import time

from common import forget, load_library, pin_to_core

LETTERS = {
    "ascii": string.ascii_lowercase * 3 + string.ascii_uppercase + string.digits + "  .,-_:/",
    "latin": string.ascii_lowercase * 2 + "éèàüöäßñç ",
    "cyrillic": "абвгдежзийклмнопрстуфхцчшщъыьэюя  ,.",
    "cjk": "日本語漢字東京大阪名前住所電話番号会社製品価格数量注文、。",
    "emoji": string.ascii_lowercase + "  😀🎉👍🚀",
    "quotes": string.ascii_lowercase * 2 + '  "\\/\n\t',
}


class Shape:
    def __init__(self, seed):
        r = self.r = random.Random(seed)
        self.seed = seed
        self.size = r.choice([150, 600, 2500, 10_000, 40_000, 200_000, 1_000_000])
        self.keys = r.choice([1, 2, 3, 5, 5, 8, 8, 12, 20, 32, 50])
        self.key_len = r.choice([(1, 4), (3, 12), (3, 12), (8, 24), (20, 50)])
        self.key_letters = r.choice(["ascii"] * 8 + ["latin", "cyrillic", "cjk"])
        self.regular = r.choice(["fixed", "fixed", "fixed", "optional", "optional", "shuffled", "many layouts", "sparse", "one-time keys"])
        self.spacing = r.choice(["compact", "compact", "compact", "spaced", "indented", "indented"])
        self.text = r.choice(["ascii"] * 4 + ["rare", "latin", "cyrillic", "cjk", "emoji", "quotes"])  # rare: ASCII, but for one character in every other string
        self.escaped = r.random() < 0.25
        self.str_len = r.choice([(0, 7), (4, 20), (4, 20), (10, 40), (30, 120), (200, 1500)])
        kinds = ["int", "bigger int", "float", "short float", "string", "enum", "bool", "null", "object", "numbers", "strings", "empty", "date"]
        self.kinds = r.choices(kinds, [4, 2, 3, 2, 8, 3, 2, 1, 3, 2, 2, 1, 1], k=r.choice([1, 2, 4, 8]))
        self.input = r.choice(["bytes", "bytes", "str"])
        self.vocabulary = [self.key(i) for i in range(max(self.keys, 1) if self.regular != "sparse" else self.keys * 8)]
        self.schema = [(k, r.choice(self.kinds)) for k in self.vocabulary]
        self.layouts = [r.sample(self.schema, r.randint(1, len(self.schema))) for _ in range(300 if self.regular == "many layouts" else 1)]
        self.enum = ["".join(r.choices(string.ascii_lowercase, k=r.randint(2, 14))) for _ in range(8)]

    def key(self, i):
        r = self.r
        return "".join(r.choices(LETTERS[self.key_letters][:62], k=r.randint(*self.key_len))).strip() + ("" if self.key_len[0] > 2 else str(i))

    def value(self, kind, depth):
        r = self.r
        if kind == "int":
            return r.randrange(1000)
        if kind == "bigger int":
            return r.randrange(-(10**9), 10**12)
        if kind == "float":
            return r.uniform(-180, 180)
        if kind == "short float":
            return round(r.uniform(0, 1000), 2)
        if kind == "string":
            text = "".join(r.choices(LETTERS["ascii" if self.text == "rare" else self.text], k=r.randint(*self.str_len)))
            if self.text == "rare" and r.random() < 0.5:
                i = r.randint(0, len(text))
                text = text[:i] + r.choice("é’—🎉") + text[i:]
            return text
        if kind == "enum":
            return r.choice(self.enum)
        if kind == "bool":
            return r.random() < 0.5
        if kind == "null":
            return None
        if kind == "date":
            return f"20{r.randrange(10, 27)}-{r.randrange(1, 13):02}-{r.randrange(1, 29):02}T{r.randrange(24):02}:{r.randrange(60):02}:{r.randrange(60):02}Z"
        if kind == "empty":
            return r.choice([[], {}, ""])
        if kind == "numbers":
            return [r.uniform(-1, 1) if r.random() < 0.5 else r.randrange(10**5) for _ in range(r.randrange(12))]
        if kind == "strings":
            return [self.value("string", 0) for _ in range(r.randrange(5))]
        return self.record(depth + 1) if depth < 3 else r.randrange(10)

    def record(self, depth=0):
        r = self.r
        fields = self.schema
        if self.regular == "optional":
            fields = [f for f in fields if r.random() < 0.75]
        elif self.regular == "shuffled":
            fields = r.sample(fields, len(fields))
        elif self.regular == "many layouts":
            fields = r.choice(self.layouts)
        elif self.regular == "sparse":
            fields = [f for f in fields if r.random() < 0.125]
        elif self.regular == "one-time keys":
            fields = [(k + str(r.randrange(10**9)), v) for k, v in fields]
        return {k: self.value(v, depth) for k, v in fields}

    def document(self):
        one = self.dump(self.record())
        n = max(1, round(self.size / max(2, len(one))))
        return self.dump(self.record() if n == 1 else [self.record() for _ in range(n)])

    def dump(self, x):
        layout = {"compact": {"separators": (",", ":")}, "spaced": {}, "indented": {"indent": 2}}[self.spacing]
        return json.dumps(x, ensure_ascii=self.escaped, **layout).encode()

    def __str__(self):
        return (f"#{self.seed} {self.input}, {self.size} bytes, {self.spacing}; {self.keys} {self.key_letters} keys of {self.key_len[0]}-{self.key_len[1]}, {self.regular}; "
                f"{', '.join(sorted(set(self.kinds)))}" + (f"; {self.text}{' escaped' if self.escaped and self.text != 'ascii' else ''} text of {self.str_len[0]}-{self.str_len[1]}" if {"string", "strings"} & set(self.kinds) else ""))


def measure(libs, docs, as_str, rounds=7):
    times = {n: [] for n in libs}
    order = list(libs)
    repeat = max(1, round(400_000 / sum(map(len, docs))))
    for i in range(rounds + 1):
        random.shuffle(order)
        for name in order:
            fn = libs[name]
            forget()
            total = 0
            for _ in range(repeat):
                batch = [d.decode() for d in docs] if as_str else docs  # new objects: some libraries cache the UTF-8 form in a str
                start = time.perf_counter_ns()
                for d in batch:
                    fn(d)
                total += time.perf_counter_ns() - start
            if i:
                times[name].append(total / repeat)
    return {n: statistics.median(sorted(t)[: rounds // 2 + 1]) for n, t in times.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shapes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", help="comma-separated numbers of shapes")
    ap.add_argument("--libs", default="jetjson,braced,orjson,ssrjson,fastsimdjson,jiter,msgspec")
    ap.add_argument("--show", type=int, default=25)
    ap.add_argument("--cpu", type=int, default=4)
    a = ap.parse_args()
    pin_to_core(a.cpu)
    libs = {n: f for n in a.libs.split(",") if (f := load_library(n)) is not None}
    if len(libs) < 2:
        sys.exit("install other libraries to compare with: pip install braced orjson ssrjson fastsimdjson jiter msgspec")
    for_str = dict(libs)
    if "jiter" in libs:  # takes bytes only
        for_str["jiter"] = lambda d, jiter=libs["jiter"]: jiter(d.encode())
    first = next(iter(libs))
    results = []
    for seed in [int(x) for x in a.only.split(",")] if a.only else range(a.seed * 1000, a.seed * 1000 + a.shapes):
        shape = Shape(seed)
        docs, size = [], 0
        while size < 700_000 and len(docs) < 3000:
            docs.append(shape.document())
            size += len(docs[-1])
        want = json.loads(docs[0])
        for name, fn in libs.items():
            assert fn(docs[0]) == want, (name, shape)
        t = measure(for_str if shape.input == "str" else libs, docs, shape.input == "str")
        rival = min((n for n in t if n != first), key=t.get)
        results.append((t[rival] / t[first], rival, size / t[first] * 1000, {n: t[n] / t[first] for n in t}, str(shape)))
        if len(results) % 20 == 0:
            print(f"{len(results)} shapes, {sum(x[0] > 1 for x in results)} of them fastest with {first}", flush=True)
    results.sort(key=lambda x: x[0])
    ratios = [x[0] for x in results]
    print(f"\n{first} was the fastest on {sum(x > 1 for x in ratios)} of {len(ratios)} shapes.  Time of the best other library / time of {first}: "
          f"lowest {ratios[0]:.2f}, median {statistics.median(ratios):.2f}, geometric mean {statistics.geometric_mean(ratios):.2f}, highest {ratios[-1]:.2f}\n")
    for ratio, rival, speed, all_ratios, text in results[: a.show]:
        print(f"{ratio:5.2f}x {rival:8} {speed:6.0f} MB/s  {text}")


if __name__ == "__main__":
    main()
