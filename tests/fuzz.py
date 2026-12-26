"""Differential fuzzer: jetjson against the standard library.

    python tests/fuzz.py [--seconds 30] [--jobs 8] [--seed N]

Each worker generates documents from a small pool of object layouts (so that layouts are learned, broken
off half way, extended and forgotten again), writes them in every whitespace style, and also corrupts
them.  jetjson must accept what RFC 8259 allows, except for unpaired surrogates and a byte order mark, and
return the same values, types and key order as the standard library.
"""
import argparse
import faulthandler
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time

faulthandler.enable()


def reject_constant(name):
    raise ValueError(name)


def has_surrogate(o):
    todo = [o]
    while todo:
        x = todo.pop()
        if type(x) is str:
            if not x.isascii() and any("\ud800" <= c <= "\udfff" for c in x):
                return True
        elif type(x) is dict:
            todo.extend(x)
            todo.extend(x.values())
        elif type(x) is list:
            todo.extend(x)
    return False


def image(text):
    """How the parser sees a non-ASCII str: see image_of() in _core.c."""
    return bytes(c if c < 0x80 else 0xF8 | (min(c, 0xFFFF) & 7) for c in map(ord, text))


class LoneSurrogate(ValueError):
    pass


def check_pairs(pairs):
    """Sees every key and value, including those that a repeated key later replaces."""
    for kv in pairs:
        if has_surrogate(list(kv)):
            raise LoneSurrogate
    return dict(pairs)


SURROGATE_ESCAPE = re.compile(r"\\u[dD][89a-fA-F]")


def reference(data):
    """(accepted, value) according to RFC 8259, using the standard library.  Unlike it, we reject
    lone surrogates."""
    try:
        text = data.decode("utf-8") if isinstance(data, bytes) else data
        if text.startswith("\ufeff"):
            return False, None
        hook = check_pairs if SURROGATE_ESCAPE.search(text) else None
        value = json.loads(text, parse_constant=reject_constant, object_pairs_hook=hook)
    except (ValueError, RecursionError) as e:
        return False, e
    return not (hook and has_surrogate(value)), value


def identical(a, b):
    todo = [(a, b)]
    while todo:
        x, y = todo.pop()
        t = type(x)
        if t is not type(y):
            return False
        if t is dict:
            if len(x) != len(y) or list(x) != list(y):
                return False
            todo.extend(zip(x.values(), y.values()))
        elif t is list:
            if len(x) != len(y):
                return False
            todo.extend(zip(x, y))
        elif t is float:
            if x != y or math.copysign(1, x) != math.copysign(1, y):
                return False
        elif x != y:
            return False
    return True


class Gen:
    ALPHABETS = [
        "abcdefghijklmnopqrstuvwxyz _-0123456789",
        "aé ü ß ñ Ã ÿ\x80\x7f",
        "привет мир Ωλ א",
        "日本語テキスト漢字かな、。",
        "a日é😀𝄞z\u2028\uffff\ue000\ud7ff\u0800\u07ff",
        '"\\/\b\f\n\r\t\x00\x1f<>&\'',
    ]

    def __init__(self, seed):
        self.r = random.Random(seed)
        self.new_pool()

    def new_pool(self):
        r = self.r
        self.words = []
        self.keys = [self.key() for _ in range(r.choice([3, 8, 40, 200]))]
        self.words = [self.string() for _ in range(6)] + ["".join(r.choices(self.ALPHABETS[0], k=r.randrange(7, 33))) for _ in range(6)]
        if r.random() < 0.3:  # names that differ only in their real characters, not in their image
            for _ in range(r.choice([1, 3])):
                k = "".join(r.choices(r.choice(self.ALPHABETS[:5]) + r.choice(self.ALPHABETS[2:5]), k=r.choice([1, 2, 3, 5, 8, 12, 16, 20, 30, 33, 40, 70])))
                self.keys += [self.lookalike(k, 0.5) for _ in range(r.choice([2, 5, 20]))]
        self.layouts = []
        for _ in range(r.choice([1, 2, 5, 20])):
            n = r.choice([1, 2, 3, 5, 6, 8, 9, 10, 11, 16, 17, 21, 22, 29, 30, 31, 32, 42, 43, 63, 64, 65, 90])
            ks = list(dict.fromkeys(r.choice(self.keys) if r.random() < 0.7 else self.key() for _ in range(n)))
            self.layouts.append(ks)

    def key(self):
        r = self.r
        x = r.random()
        if x < 0.75:
            n = r.choice([0, 1, 2, 5, 7, 8, 9, 12, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 40, 63, 64, 65, 100])
            return "".join(r.choices(self.ALPHABETS[0], k=n))
        return self.string()

    def string(self):
        r = self.r
        x = r.random()
        if x < 0.1 and self.words:  # texts that come again
            return r.choice(self.words)
        n = r.randrange(0, 12) if x < 0.4 else r.randrange(0, 80) if x < 0.95 else r.randrange(80, 700) if x < 0.997 else r.randrange(700, 12000)
        s = "".join(r.choices(self.ALPHABETS[0] if r.random() < 0.6 else r.choice(self.ALPHABETS), k=n))
        if s and r.random() < 0.3:  # one odd character at a random place: lands on every SIMD offset
            i = r.randrange(len(s) + 1)
            s = s[:i] + r.choice(r.choice(self.ALPHABETS)) + s[i:]
        return s

    def lookalike(self, s, share):
        """Replace some non-ASCII characters by others with the same image."""
        r = self.r
        out = []
        for c in s:
            o = ord(c)
            if o >= 0x80 and r.random() < share:
                for _ in range(3):
                    other = o ^ 8 << r.randrange(17) if o < 0x10000 or r.random() < 0.5 else r.randrange(0x10000, 0x110000)
                    if 0x80 <= other <= 0x10FFFF and not 0xD800 <= other <= 0xDFFF and image(chr(other)) == image(c):
                        c = chr(other)
                        break
            out.append(c)
        return "".join(out)

    def number(self):
        r = self.r
        k = r.randrange(9)
        if k < 3:
            return str(r.choice([0, 1, -1, 5, -5, -6, 9, 10, 255, 256, 257, 1023, 1024, 1025, r.randrange(-3000, 3000)]))
        if k == 3:
            b = r.choice([30, 31, 32, 53, 59, 60, 61, 62, 63, 64, 65, 70, 90, 128])
            return str(r.choice([1, -1]) * ((1 << b) + r.randrange(-3, 4)))
        if k == 4:
            n = r.randrange(1, 24) if r.random() < 0.8 else r.randrange(20, 320)
            return r.choice(["", "-"]) + str(r.randrange(10 ** (n - 1), 10**n))
        if k == 5:
            return repr(r.uniform(-1000, 1000))
        if k == 6:
            return repr(r.choice([1, -1]) * r.random() * 10.0 ** r.randrange(-330, 308))
        if k == 7:
            i = str(r.randrange(10 ** r.randrange(0, 20)))
            f = "".join(r.choices("0123456789", k=r.randrange(1, 24)))
            return r.choice(["", "-"]) + i + "." + f + r.choice(["", "", "e" + str(r.randrange(-30, 30)), "E+" + str(r.randrange(400)), "e-" + str(r.randrange(400))])
        return r.choice(["-0", "0.0", "-0.0", "0e0", "1e5", "1E5", "1e+5", "1e-5", "0.1", "1.0", "-0e-0", "123456789012345678901234567890", "9007199254740993", "9007199254740992.5",
                         "2.2250738585072011e-308", "2.2250738585072014e-308", "4.9e-324", "2.4703282292062327e-324", "2.4703282292062328e-324", "1.7976931348623157e308", "1.7976931348623159e308", "1e999", "-1e999",
                         "0.000000000000000000000000000000000000000000000000001", "100000000000000000000000000000000000000.5", "1" + "0" * 40, "0." + "0" * 30 + "1", "1e00000000000000000001",
                         "0." + "0" * r.randrange(1, 25), "-0." + "0" * r.randrange(1, 25), "0." + "0" * r.randrange(1, 20) + str(r.randrange(1, 10**6))])

    def value(self, depth):
        r = self.r
        x = r.random()
        self.budget -= 1
        if depth <= 0 or self.budget <= 0 or x < 0.5:
            k = r.randrange(10)
            if k < 4:
                return ("s", self.string())
            if k < 8:
                return ("n", self.number())
            return ("l", r.choice(["true", "false", "null"]))
        if x < 0.72:
            n = r.choice([0, 1, 1, 2, 2, 3, 5, 10])
            if r.random() < 0.15:  # integers: the parser reads them in blocks
                lo, hi = r.choice([(0, 10), (0, 256), (0, 1100), (-128, 128), (0, 10**5), (-(10**9), 10**9)])
                numbers = [("n", str(r.randrange(lo, hi))) for _ in range(r.choice([3, 5, 9, 17, 40]))]
                if r.random() < 0.3:  # and these as well
                    numbers = [("l", r.choice(["true", "false", "null"])) for _ in numbers]
                if r.random() < 0.3:
                    numbers[r.randrange(len(numbers))] = self.value(0)
                return ("a", numbers)
            if r.random() < 0.5:  # records: consecutive objects with one layout
                ks = r.choice(self.layouts)
                return ("a", [self.obj(depth - 1, ks) for _ in range(n)])
            return ("a", [self.value(depth - 1) for _ in range(n)])
        return self.obj(depth - 1, r.choice(self.layouts))

    def obj(self, depth, ks):
        r = self.r
        ks = list(ks)
        x = r.random()
        if x < 0.35 and ks:
            y = r.randrange(6)
            if y == 0:
                ks = ks[: r.randrange(len(ks) + 1)]
            elif y == 1:
                del ks[r.randrange(len(ks))]
            elif y == 2:
                ks.insert(r.randrange(len(ks) + 1), self.key())
            elif y == 3:
                r.shuffle(ks)
            elif y == 4:
                ks.append(r.choice(ks))  # duplicate
            else:
                ks = ks + [self.key() for _ in range(r.randrange(1, 4))]
        return ("o", [(k, self.value(depth if len(ks) < 12 else min(depth, 1))) for k in ks])

    # -- writing it down

    def esc(self, s):
        r = self.r
        m = self.escape_mode
        if m == 0:
            return json.dumps(s, ensure_ascii=False)
        if m == 1:
            return json.dumps(s)
        out = ['"']
        for c in s:
            o = ord(c)
            if o < 0x20 or c in '"\\':
                out.append(json.dumps(c)[1:-1] if r.random() < 0.7 else "\\u%04x" % o)
            elif r.random() < 0.05:
                if o > 0xFFFF:
                    o -= 0x10000
                    out.append("\\u%04X\\u%04x" % (0xD800 + (o >> 10), 0xDC00 + (o & 0x3FF)))
                else:
                    out.append("\\/" if c == "/" else "\\u%04X" % o)
            else:
                out.append(c)
        out.append('"')
        return "".join(out)

    def ws(self):
        r = self.r
        return "" if r.random() < 0.6 else "".join(r.choices(" \t\n\r", k=r.choice([1, 2, 7, 31, 32, 33, 40, 70])))

    def write(self, v, level=0):
        kind, x = v
        st = self.style
        if kind == "s":
            return self.esc(x)
        if kind in "nl":
            return x
        o, c = "{}" if kind == "o" else "[]"
        items = [(self.esc(k), self.write(y, level + 1)) for k, y in x] if kind == "o" else [(None, self.write(y, level + 1)) for y in x]
        if st == "random":
            return o + self.ws() + ",".join(self.ws() + ("" if k is None else k + self.ws() + ":" + self.ws()) + y + self.ws() for k, y in items) + c
        colon = {"compact": ":", "spaced": ": ", "jackson": " : ", "odd": " :", "wide": ":" + " " * 9}.get(st, ": ")
        parts = [y if k is None else k + colon + y for k, y in items]
        if st in ("compact", "odd"):
            return o + ",".join(parts) + c
        if st in ("spaced", "wide"):
            return o + ", ".join(parts) + c
        if not parts:
            return o + c
        nl = self.newline
        pad = self.indent
        return o + nl + pad * (level + 1) + ("," + nl + pad * (level + 1)).join(parts) + nl + pad * level + c

    def document(self):
        r = self.r
        self.style = r.choice(["compact", "compact", "spaced", "pretty", "pretty", "jackson", "odd", "wide", "random"])
        self.escape_mode = r.randrange(3)
        self.newline = r.choice(["\n", "\r\n"])
        self.indent = r.choice(["  ", "    ", "\t", " "])
        self.budget = r.choice([10, 40, 40, 150, 150, 600, 3000])  # values, more or less
        s = self.write(self.value(r.choice([0, 1, 2, 3, 4])))
        if r.random() < 0.1:
            s = self.ws() + s + self.ws()
        return s

    def corrupt(self, b):
        r = self.r
        b = bytearray(b)
        for _ in range(r.choice([1, 1, 1, 2, 4])):
            k = r.randrange(8)
            i = r.randrange(len(b) + 1)
            if k == 7:  # a run of junk, preferably right behind a token
                i = r.choice([j + 1 for j in range(max(0, i - 200), min(len(b), i + 200)) if b[j] in b",:[{"] or [i])
                b[i:i] = r.choice([b"\xff", "é".encode(), "日".encode(), b" ", b"\t"]) * r.choice([1, 8, 31, 32, 33, 40, 64, 65])
            if k == 0:
                del b[i:]
            elif k == 1:
                del b[i : i + r.randrange(1, 5)]
            elif k == 2:
                b[i:i] = r.choice([b'"', b"\\", b",", b":", b"{", b"}", b"[", b"]", b"0", b"-", b".", b"e", b"\x00", b"\x1f", b" ", b"\xff", b"\xc3", b"\xe3\x81", b"\xf0\x9f\x98", b"\xed\xa0\x80", b"\xc0\xaf", b"\\u", b"\\ud83d", b"tru", b"NaN", b"\x0b"])
            elif k == 3 and i < len(b):
                b[i] ^= 1 << r.randrange(8)
            elif k == 4 and i < len(b):
                b[i] = r.randrange(256)
            elif k == 5 and b:
                j = r.randrange(len(b))
                b[i:i] = b[j : j + r.randrange(1, 40)]
            elif k == 6 and b:
                j = min(i, len(b) - 1)
                b[j : j + 1] = bytes(r.choice(b'{}[]",:0-.eE \n') for _ in range(2))
        return bytes(b)


def check(loads, data, note):
    ok, want = reference(data)
    try:
        got = loads(data)
    except ValueError as e:
        if ok:
            report(data, f"rejected valid input ({note}): {e!r}")
        return False
    if not ok:
        report(data, f"accepted invalid input ({note}): {want!r:.200}")
    if not identical(got, want):
        report(data, f"different result ({note})\ngot  {got!r:.400}\nwant {want!r:.400}")
    return got


def report(data, message):
    """Save the input for replay and stop."""
    raw = data if isinstance(data, bytes) else data.encode("utf-8", "surrogatepass")
    name = os.path.join(tempfile.gettempdir(), f"jetjson-fuzz-{os.getpid()}.json")
    with open(name, "wb") as f:
        f.write(raw)
    raise AssertionError(f"{message}\ninput: {len(raw)} bytes, saved to {name}\n{raw[:300]!r}")


def mutate_result(o, r):
    """Use the result the way programs do: the dicts must behave like any other dict."""
    todo, n = [o], 0
    while todo and n < 50:
        x = todo.pop()
        n += 1
        if type(x) is dict:
            twin = dict(json.loads(json.dumps(x)))
            before = x.copy()
            for _ in range(3):
                k = r.randrange(8)
                key = r.choice(list(x)) if x and r.random() < 0.7 else "new%d" % r.randrange(5)
                if k == 0:
                    x[key] = twin[key] = 1
                elif k == 1:
                    assert (x.pop(key, None) is None) == (twin.pop(key, None) is None)
                elif k == 2 and x:
                    assert x.popitem()[0] == twin.popitem()[0]
                elif k == 3:
                    x.update({key: 2, "z": 3}), twin.update({key: 2, "z": 3})
                elif k == 4:
                    x.setdefault(key, 4), twin.setdefault(key, 4)
                elif k == 5:
                    assert list(reversed(x)) == list(reversed(twin)) and (key in x) == (key in twin)
                elif k == 6:
                    x |= {key: 5}
                    twin |= {key: 5}
                elif k == 7:
                    x[5] = twin[5] = 6  # a key that is not a string
            assert list(x) == list(twin) and len(x) == len(twin) and x == twin, (x, twin)
            sys.getsizeof(x)
            todo.extend(before.values())
        elif type(x) is list:
            todo.extend(x[:10])


def worker(seed, seconds):
    from jetjson import _core

    loads = _core.loads
    g = Gen(seed)
    r = g.r
    end = time.time() + seconds
    docs = bad = 0
    while time.time() < end:
        for _ in range(60):
            text = g.document()
            data = text.encode()
            for _ in range(r.choice([1, 2, 3])):
                got = check(loads, data, "bytes")
            if r.random() < 0.6:
                check(loads, text, "str")
                broken = g.corrupt(data).decode("utf-8", r.choice(["ignore", "replace", "surrogateescape"]))
                if not has_surrogate(broken):
                    bad += check(loads, broken, "corrupted str") is False
                if not text.isascii() and len(text) < 20000:
                    for share in (0.02, 1):
                        check(loads, g.lookalike(text, share), "lookalike")
                    check(loads, '["\U0001F600", ' + text + "]", "four-byte str")
                    bad += check(loads, image(text), "image as bytes") is False
            if r.random() < 0.1:
                assert identical(loads(bytearray(data)), loads(memoryview(data)))
            if r.random() < 0.3:
                mutate_result(got, r)
            for _ in range(3):
                bad += check(loads, g.corrupt(data), "corrupted") is False
            docs += 1
        x = r.random()
        if x < 0.25:
            g.new_pool()
        elif x < 0.30:
            _core._clear_cache()
        elif x < 0.35:
            gc.collect()
    print(f"seed {seed}: {docs} documents, {bad} corrupted ones rejected, {_core._stats()}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=random.randrange(10**6))
    ap.add_argument("--worker", action="store_true")
    a = ap.parse_args()
    if a.worker:
        worker(a.seed, a.seconds)
        sys.exit()
    cmd = [sys.executable, "-X", "faulthandler", os.path.abspath(__file__), "--worker", "--seconds", str(a.seconds), "--seed"]
    ps = [subprocess.Popen(cmd + [str(a.seed + i)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT) for i in range(a.jobs)]
    failed = 0
    for i, p in enumerate(ps):
        out = p.communicate()[0].decode("utf-8", "replace")
        if p.returncode:
            failed += 1
            print(f"FAILED seed {a.seed + i} exit {p.returncode & 0xFFFFFFFF:#x}\n{out[-3000:]}")
        else:
            print(out.strip())
    sys.exit(1 if failed else 0)
