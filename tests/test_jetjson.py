import _thread
import codecs
import copy
import ctypes
import functools
import gc
import importlib.util
import io
import itertools
import json
import math
import operator
import os
import pickle
import random
import signal
import subprocess
import sys
import threading
import tracemalloc

import conformance
import jetjson
import pytest
from fuzz import Gen, check, identical, reference
from jetjson import JSONDecodeError, _core, loads

RECORDS = [{"id": i, "name": f"user {i}", "tags": ["a", "b"], "geo": {"lat": i / 7, "lon": -i / 3}, "ok": i % 2 == 0} for i in range(50)]


@pytest.fixture(autouse=True)
def fresh():
    _core._clear_cache()


@pytest.fixture
def no_digits_limit():
    old = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(0)
    yield
    sys.set_int_max_str_digits(old)


def run_python(code, **env):
    """What a separate interpreter prints when it runs the code."""
    out = subprocess.run([sys.executable, "-X", "faulthandler", "-c", code], capture_output=True, text=True, env={**os.environ, **env})
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout.strip()


@pytest.mark.parametrize("text", ['0', '-0', '1', '-5', '-6', '256', '257', '1024', '1025', '1073741823', '1073741824', '1152921504606846975', '1152921504606846976', '9223372036854775808',
                                  '18446744073709551615', '18446744073709551616', '-18446744073709551617', '1' * 100, '9' * 200, '9' * 201, '-' + '7' * 4000,
                                  '0.0', '-0.0', '1.5', '0.1', '1e5', '1E+5', '1e-5', '1e308', '1e309', '-1e309', '5e-324', '2e-324', '2.2250738585072011e-308', '0.000000000000000', '0.0000000000000001',
                                  '9007199254740993', '9007199254740993.0', '123456789012345678901234567890.5', '1.7976931348623157e308', '0.30000000000000004', '100000000000000000000000.5e-10',
                                  'true', 'false', 'null', '""', '"a"', '"\\u00e9"', '"é"', '"\\ud83d\\ude00"', '"😀"', '"日本"', '[]', '{}', '[[],{}]', ' [ 1 , 2 ] ', '{"":0}', '{"a":{"a":{"a":[]}}}'])
@pytest.mark.parametrize("kind", [str, bytes])
def test_values(text, kind):
    data = text if kind is str else text.encode()
    got, want = loads(data), json.loads(text)
    assert identical(got, want)
    assert repr(got) == repr(want)


def test_input_types():
    raw = json.dumps(RECORDS).encode()
    for data in (raw, bytearray(raw), memoryview(raw), raw.decode(), memoryview(b"xx" + raw)[2:]):
        assert loads(data) == RECORDS

    class S(str):
        pass

    class B(bytes):
        pass

    assert loads(S('["é", 1]')) == loads(B('["é", 1]'.encode())) == ["é", 1]
    for bad in (None, 1, []):
        with pytest.raises(TypeError, match="must be str, bytes, bytearray or memoryview, not"):
            loads(bad)
    with pytest.raises(TypeError):
        loads()
    assert jetjson.load(io.BytesIO(raw)) == jetjson.load(io.StringIO(raw.decode())) == RECORDS


def test_buffer_errors_are_passed_on():
    released = memoryview(b"[1]")
    released.release()
    with pytest.raises(ValueError, match="released"):
        loads(released)
    with pytest.raises(BufferError):
        loads(memoryview(b"[1, 2, 3]")[::2])

    class Interrupted:
        def __buffer__(self, flags):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        loads(Interrupted())


def test_releasing_a_buffer_may_parse_something_else():
    inner = []

    class Doc:
        def __init__(self, raw):
            self.raw = raw

        def __buffer__(self, flags):
            return memoryview(self.raw)

        def __release_buffer__(self, view):
            inner.append(loads(bytearray(b'{"balance": 999, "owner": "mallory"}')))
            with pytest.raises(ValueError):
                loads(bytearray(b'["another error", '))

    for _ in range(3):
        assert loads(Doc(b'{"balance": 100, "owner": "alice"}')) == {"balance": 100, "owner": "alice"}
    with pytest.raises(JSONDecodeError) as e:
        loads(Doc(b'{"balance": 100, "owner": alice}'))
    assert e.value.pos == 26 and len(inner) == 4


def test_conformance(no_digits_limit):
    count, bad = conformance.run()
    assert count["accept"] > 6000 and count["reject"] > 10000 and not bad


@pytest.mark.parametrize("text, message, pos", [
    ("", "Expecting value", 0), ("  ", "Expecting value", 2), ("[1,]", "Expecting value", 3), ("[1 2]", "Expecting ',' delimiter", 3), ("[1", "Expecting ',' delimiter", 2),
    ('{"a" 1}', "Expecting ':' delimiter", 5), ('{"a":1,}', "Expecting property name enclosed in double quotes", 7), ("{1:2}", "Expecting property name enclosed in double quotes", 1),
    ('["abc', "Unterminated string starting at", 1), ('"\\x"', "Invalid \\escape", 1), ('"\\u12g4"', "Invalid \\uXXXX escape", 1), ('"a\nb"', "Invalid control character at", 2),
    ("1 2", "Extra data", 2), ("nul", "Expecting value", 0), ("NaN", "Expecting value", 0), ("01", "Leading zeros are not allowed in numbers", 0), ("[1.]", "Expecting a digit after the decimal point", 3),
    ('"\\ud800"', "Unpaired surrogate in \\uXXXX escape", 1), ('["é", x]', "Expecting value", 6), ('["日本", "😀", ?]', "Expecting value", 12),
])
def test_errors(text, message, pos):
    for data in (text, text.encode()):
        with pytest.raises(json.JSONDecodeError) as e:
            loads(data)
        assert (e.value.msg, e.value.pos, e.value.doc) == (message, pos, text)
    assert JSONDecodeError is json.JSONDecodeError


def test_strictness():
    for bad in (b"\xef\xbb\xbf1", b'"\xff"', b'"\xc0\xaf"', b'"\xed\xa0\x80"', b'"\xf4\x90\x80\x80"', b'"\xe3\x81', b"Infinity", b"-Infinity", b"'a'", b"[1]\x00", b"\x00", b"[1]]", '"\ud800"', '{"\udfff":1}'):
        with pytest.raises(ValueError):
            loads(bad)


@pytest.mark.parametrize("raw, message, pos", [
    (b'{"\x80\x80\x80\x80" x}', "Expecting ':' delimiter", 8), (b'{"\xc0\xaf" x}', "Expecting ':' delimiter", 6), (b'{"\xed\xa0\x80" x}', "Expecting ':' delimiter", 7),
    (b'{"\xf5\x80\x80\x80" x}', "Expecting ':' delimiter", 8), (b'["\x80\x80\x80\x80\x01"]', "Invalid control character at", 6), (b'["\x80\x80\x80\x80\\q"]', "Invalid \\escape", 6),
    ('{"日本" x}'.encode(), "Expecting ':' delimiter", 6),
    (b'{"id":1,' + b"\xc0" * 32 + b"}", "Expecting property name enclosed in double quotes", 8), (b"{" + b"\xc0" * 40, "Expecting property name enclosed in double quotes", 1),
])
def test_error_position_after_invalid_utf8(raw, message, pos):
    with pytest.raises(JSONDecodeError) as e:
        loads(raw)
    assert (e.value.msg, e.value.pos, e.value.doc) == (message, pos, raw.decode("utf-8", "replace"))


@pytest.mark.parametrize("junk", ["é", "\xff", "日", "😀"])
@pytest.mark.parametrize("indent", [0, 1, 31, 32, 33, 40, 100])
def test_junk_between_tokens(junk, indent):
    """Predictions must not make the parser step over text it has not checked."""
    ws = "\n" * bool(indent) + " " * (indent - 1)
    for count in (1, 31, 32, 33, 34, 64, 65):
        for text in (f"[{ws}1,{ws}2,{junk * count}3]", f'{{{ws}"a":1,{ws}"b":2,{junk * count}"c":3}}', f"[{ws}1,{junk * count}{ws}2]", f'{{{junk * count}"a":1}}', f"[{junk * count}1]"):
            for data in (text, text.encode(), text.encode("latin-1", "replace") if junk == "\xff" else text):
                for _ in range(3):
                    loads(f'[{ws}{{{ws}"a":1,{ws}"b":2,{ws}"c":3{ws}}}{ws}]')
                    with pytest.raises(ValueError):
                        loads(data)


def test_long_keys_are_not_retained():
    tracemalloc.start()
    try:
        for i in range(60):
            key = chr(97 + i % 26) * 200_000 + str(i)
            for _ in range(4):
                assert loads(json.dumps([{key: 1, "b": 2}, {"b": 3, key: 4}])) == [{key: 1, "b": 2}, {"b": 3, key: 4}]
        del key
        gc.collect()
        assert tracemalloc.get_traced_memory()[0] < 2_500_000
    finally:
        tracemalloc.stop()


def test_one_time_keys_are_not_retained():
    tracemalloc.start()
    try:
        doc = json.dumps({f"key {i}": i for i in range(300_000)}).encode()
        assert len(loads(doc)) == 300_000
        del doc
        gc.collect()
        assert tracemalloc.get_traced_memory()[0] < 3_500_000
    finally:
        tracemalloc.stop()


def test_short_strings_are_not_kept_after_a_big_document():
    """Each would keep a whole arena of the big result from being freed."""
    s = loads('["qz"]')[0]
    count = sys.getrefcount(s)
    loads("[" + " " * 100_000 + "]")
    assert sys.getrefcount(s) == count
    loads("[" + " " * 2_000_000 + "]")
    assert sys.getrefcount(s) == count - 1
    assert loads('["qz", "", "a", "qz"]') == ["qz", "", "a", "qz"]


def test_longer_texts_are_not_kept_after_a_big_document_either():
    s = loads('["completed yesterday"]')[0]
    count = sys.getrefcount(s)
    assert loads('["completed yesterday"]')[0] is s
    loads("[" + " " * 2_000_000 + "]")
    assert sys.getrefcount(s) == count - 1
    assert loads('["completed yesterday"]') == [s]


def test_nothing_is_kept_after_a_huge_document():
    for _ in range(3):
        rows = loads(json.dumps(RECORDS))
    assert _core._stats()["nodes"] > 0
    loads("[" + " " * (17 << 20) + "]")
    assert _core._stats()["nodes"] == _core._stats()["unions"] == 0
    assert loads(json.dumps(RECORDS)) == rows == RECORDS


def test_rejected_long_integers_leave_no_memory_behind():
    """Their blocks must not be recycled for small ints."""
    gc.collect()    # empties CPython's lists of objects to recycle
    small = json.dumps([1000 + i for i in range(100)])
    tracemalloc.start()
    try:
        kept = []
        for text in ("[" + ("9" * 100_000 + ",") * 20 + "1]", "[" + ("9" * 100_000 + ",") * 20 + "]"):
            for _ in range(10):
                with pytest.raises(ValueError):
                    loads(text)
                kept.append(loads(small))
        assert tracemalloc.get_traced_memory()[0] < 2_500_000
    finally:
        tracemalloc.stop()


def test_non_ascii_keys_in_str():
    rows = [{"имя": i, "возраст": str(i), "名前": [i], "größe": {"höhe": i, "länge": i}, "plain": i, "na\nïve": i, "😀": i} for i in range(20)]
    for data in (rows, rows + ["😀"], [{k: v for k, v in r.items() if k.isascii() or max(k) < "\x80"} for r in rows]):
        for text in (json.dumps(data, ensure_ascii=False), json.dumps(data, ensure_ascii=False, indent=2), json.dumps(data)):
            for _ in range(3):
                got = loads(text)
                assert identical(got, data) and identical(loads(text.encode()), data)
            assert all(a is b for a, b in zip(got[0], got[19]))     # the dicts share their keys
    assert _core._stats()["nodes"] > 0


@pytest.mark.parametrize("a, b", [("имя", "имЯ"), ("é", "á"), ("日本", "旅本"), ("x😀", "x😈"), ("é" * 40, "é" * 39 + "á"), ("日" * 33 + "a", "旅" + "日" * 32 + "a")])
def test_non_ascii_keys_that_look_alike(a, b):
    """The parser sees non-ASCII characters of a str as bytes with only three bits of them; that must not matter."""
    b = "".join(chr(ord(x) ^ 8) if x != y else x for x, y in zip(a, b))
    assert a != b
    for rows in ([{a: 1, "z": 2}, {b: 3, "z": 4}], [{"z": 1, a: 2}, {"z": 3, b: 4}], [{a: 1, b: 2}, {b: 3, a: 4}], [{a: {b: 1}}, {b: {a: 1}}]):
        for text in (json.dumps(rows, ensure_ascii=False), json.dumps(rows + ["😀"], ensure_ascii=False)):
            for _ in range(5):
                assert identical(loads(text), json.loads(text)) and identical(loads(text.encode()), json.loads(text))


def test_reordered_keys_are_learned():
    one = {f"k{i}": i for i in range(8)}
    other = dict(reversed(one.items()))
    for d in (one, other):
        for _ in range(4):
            assert list(loads(json.dumps(d)).items()) == list(d.items())
    assert _core._stats()["nodes"] == 16


def test_learning_slows_down_if_there_are_too_many_layouts():
    r = random.Random(3)
    docs = [json.dumps({f"k{i}": i for i in r.sample(range(12), 12)}) for _ in range(1500)]    # too many for 8192 nodes
    want = [list(json.loads(d).items()) for d in docs]
    assert _core._stats()["patience"] == 2
    for _ in range(8):
        assert [list(loads(d).items()) for d in docs] == want
    assert _core._stats()["patience"] >= 4


def test_dictionaries_with_one_time_keys():
    """Their keys are not looked up or remembered, but that ends when the keys start to repeat."""
    n = 0
    for text in (False, True):
        for _ in range(3):
            rows = []
            for _ in range(400):
                rows.append({f"{'ключ ' * text}{n + i} {'x' * (i % 40)}": i for i in range(3)})
                n += 3
            for data in (json.dumps(rows), json.dumps(rows, ensure_ascii=False).encode(), json.dumps(rows, ensure_ascii=False)):
                assert identical(loads(data), rows)
    assert _core._stats()["nodes"] < 100
    big = {f"id {i}": {"id": i} for i in range(5000)} | {"x": 1, "x\n": 2, "é": 3, "日本": 4}
    for ascii in (True, False):
        text = json.dumps(big, ensure_ascii=ascii)
        for _ in range(3):
            assert identical(loads(text), big) and identical(loads(text.encode()), big)
        broken = text[: len(text) // 2]
        for data in (broken, broken.encode(), text.replace("id 4000", "id\n4000")):
            with pytest.raises(JSONDecodeError):
                loads(data)
    records = json.dumps([{"name": str(i), "value": i} for i in range(3000)])
    for _ in range(3):
        rows = loads(records)
    assert _core._stats()["nodes"] >= 2 and list(rows[0])[0] is list(rows[-1])[0]


RAW_HASH = """
import json, random, time
from jetjson import _core, loads
K0, K1 = 0xA0761D6478BD642F, 0xE7037ED1A0B428DB      # with PYTHONHASHSEED=0
def mix(a, b):
    x = a * b
    return (x ^ x >> 64) & (1 << 64) - 1
def word(b):
    return int.from_bytes(b, "little")
def raw_hash(s):    # for 8 bytes and more
    n, h, i = len(s), 0, 0
    while n - i > 16:
        h = mix(word(s[i:i + 8]) ^ K0 ^ h, word(s[i + 8:i + 16]) ^ K1)
        i += 16
    a = word(s[i:i + 8] if n - i >= 8 else s[n - 16:n - 8]) ^ h
    return mix(a ^ K0 ^ n, word(s[n - 8:]) ^ K1)
"""

COLLISIONS = RAW_HASH + """
plain = [c for c in range(0x23, 0x7F) if c != 0x5C]
r = random.Random(1)
while True:     # a prefix after which the hash depends on nothing any more
    p = bytes(r.choices(plain, k=16))
    t = (mix(word(p[:8]) ^ K0, word(p[8:]) ^ K1) ^ K0 ^ 32).to_bytes(8, "little")
    if all(c in plain for c in t):
        break
assert len({raw_hash(p + t + b"%08d" % i) for i in range(100)}) == 1
doc = b"[" + b",".join(b'{"' + p + t + b'%08d":1}' % i for i in range(8000) for _ in range(2)) + b"]"
start = time.perf_counter()
want = json.loads(doc)
between = time.perf_counter()
assert loads(doc) == want
print((time.perf_counter() - between) / (between - start))
"""


def test_keys_with_colliding_hashes():
    """They can be made up if the hash secret is known, as it is here, and must not take quadratic time then either."""
    assert float(run_python(COLLISIONS, PYTHONHASHSEED="0")) < 40


def test_depth():
    ok = "[" * 1024 + "]" * 1024
    assert repr(loads(ok)) == ok
    for bad in ("[" * 1025 + "]" * 1025, '{"a":' * 1025 + "1" + "}" * 1025, "[" * 10**6):
        with pytest.raises(JSONDecodeError):
            loads(bad)


def test_int_digits_limit():
    for n in (4301, 5000, 5001, 7000):
        for text in ("3" * n, "[" + "3" * n + ', "x"]', '{"a": -' + "3" * n + "}"):
            with pytest.raises(ValueError, match="4300"):
                loads(text)
    assert loads("3" * 4300) == int("3" * 4300)


@pytest.mark.parametrize("n", [201, 4299, 4300, 4301, 4999, 5000, 5001, 5002, 5009, 5400, 6000, 6001, 20000])
def test_very_long_integers(n, no_digits_limit):
    r = random.Random(n)
    for digits in ("1" + "0" * (n - 1), "9" * n, "".join(r.choices("123456789", k=n))):
        x = int(digits)
        got = loads(f'[{digits}, -{digits}, "x", {{"a": {digits}, "b": [1], "a": -{digits}}}]')
        assert got == [x, -x, "x", {"a": -x, "b": [1]}]
        assert got[0] + 1 == x + 1 and hash(got[1]) == hash(-x) and str(got[0]) == digits and got[0] * got[1] == -x * x
        with pytest.raises(JSONDecodeError):
            loads(f"[{digits}, {digits}")
    if n <= 6000:       # beyond that int() runs Python code that allocates some memory for good while it warms up
        assert leaked(lambda: loads(f'[{digits}, {{"a": {digits}, "a": 1}}]')) < 20


def test_python_code_that_runs_during_a_call(no_digits_limit):
    """Converting a very long integer can run the garbage collector and signal handlers.  They may parse documents."""
    big = "7" * 20000
    doc = f'["first-first", "second", {big}, {{"k": [1]}}, "last"]'
    want = ["first-first", "second", int(big), {"k": [1]}, "last"]
    many = "[" + ",".join(["[]"] * 20000) + "]"
    ran = []

    class Cycle:
        def __init__(self):
            self.me = self

        def __del__(self):
            ran.append(loads('["inner-inner", "inner", "inner", {"k": [2]}, "inner"]'))

    for _ in range(3):
        Cycle()
        rows = loads(many)          # makes the next call start a collection
        assert loads(doc) == want
        rows = loads(many)
        last = "a b".partition(" ")     # the collector stops tracking such a tuple, while it is the youngest container
        assert loads(doc) == want and last and rows
    gc.collect()
    assert len(ran) == 3

    old = signal.signal(signal.SIGINT, lambda *a: ran.append(loads('["handler-handler", "handler", "handler"]')))
    try:    # no bytecode runs between the two calls, so the signal is still waiting when the second begins
        assert list(map(operator.call, [_thread.interrupt_main, functools.partial(loads, doc)]))[1] == want
    finally:
        signal.signal(signal.SIGINT, old)
    assert len(ran) == 4


TRASHCAN = """
import threading, sys
from operator import call
from jetjson import loads
class Session:
    def __del__(self):
        loads('["from the finalizer 1", "from the finalizer 2", "from the finalizer 3"]')
sys.setrecursionlimit(10**6)
depth = limit = 0
box = []
def rec():      # recursion through C code
    global depth
    depth += 1
    if depth == limit:
        box.pop()       # near the end of the C stack: the interpreter puts off releasing the list
        return
    call(rec)
def work():
    global depth, limit
    limit = -1
    try:
        rec()
    except RecursionError:
        pass
    deepest = depth
    for back in (3, 10, 40):
        depth, limit = 0, deepest - back
        box.append([[], ["a list"]] if MODE == "plain" else [Session()])
        last = None if MODE == "plain" else []      # the youngest container, before which the new ones are listed
        rec()
        if MODE == "error":
            try:
                loads('[["a"],["b"],["c"],["d"],["e"], ?')
            except ValueError as e:
                assert e.pos == 32
        want = ["first-first", "second", {"k": 2}, "last", [3]]
        assert loads('["first-first","second",{"k":[1],"k":2},"last",[3]]') == want
        ok.append(1)
ok = []
threading.stack_size(512 * 1024)
t = threading.Thread(target=work)
t.start()
t.join()
print(len(ok))
"""


@pytest.mark.parametrize("mode", ["plain", "repeated key", "error"])
def test_containers_whose_release_was_put_off(mode):
    assert run_python(f"MODE = {mode!r}{TRASHCAN}") == "3"


def test_replaced_strict_error_handler_is_not_called():
    def handler(e):
        loads('["from the handler"]')
        return "?", e.end

    codecs.register_error("strict", handler)
    try:
        for n in (10, 3_000_000):
            with pytest.raises(JSONDecodeError, match="Invalid UTF-8"):
                loads(b'["' + "é".encode() * n + b'\xff"]')
            assert loads('["' + "é" * n + '"]') == loads(('["' + "é" * n + '"]').encode()) == ["é" * n]
    finally:
        codecs.register_error("strict", codecs.strict_errors)


def test_duplicates_and_order():
    assert list(loads('{"b":1,"a":2,"b":3}').items()) == [("b", 3), ("a", 2)]
    assert loads('[{"a":1,"\\u0061":2},{"a":1,"\\u0061":2},{"a":1,"\\u0061":2}]') == [{"a": 2}] * 3
    for _ in range(4):
        assert loads('{"a":[1],"b":[2],"a":[3]}') == {"a": [3], "b": [2]}


@pytest.mark.parametrize("n", [1, 5, 6, 11, 29, 30, 31, 42, 43, 64, 65, 200, 3000])
def test_dicts_are_ordinary(n):
    """Whether or not the layout has been learned, results behave like dicts made by the standard library."""
    text = json.dumps([{f"key{i}": i for i in range(n)}] * 5)
    for d in loads(text):
        ref = {f"key{i}": i for i in range(n)}
        assert type(d) is dict and d == ref and list(d) == list(ref) and list(reversed(d)) == list(reversed(ref))
        assert d.get("nope") is None and "nope" not in d and d.copy() == ref == dict(d) == {**d} == copy.deepcopy(d) == pickle.loads(pickle.dumps(d))
        for x in (d, ref):
            x["new"] = 1
            del x["key0"]
            x["key0"] = 2
            x.setdefault("other", 3)
            x[1] = 4
        assert d == ref and list(d) == list(ref)
        assert d.popitem() == ref.popitem() and d.pop("new") == 1
        assert sys.getsizeof(d) > 0 and (lambda **k: k)(**{k: v for k, v in d.items() if type(k) is str})["key0"] == 2
        d.clear()
        assert d == {} and not d


def test_as_namespace():
    ns = [loads('{"x": 2, "y": 3}') for _ in range(4)][-1]
    exec("z = x * y", ns)
    assert ns["z"] == 6
    o = type("O", (), {})()
    o.__dict__ = [loads('{"x": 2, "y": 3}') for _ in range(4)][-1]
    o.w = 5
    assert (o.x, o.y, o.w) == (2, 3, 5) and vars(o) == {"x": 2, "y": 3, "w": 5}


def test_shared_layout_is_isolated():
    a, b = [loads('[{"x":1,"y":2},{"x":3,"y":4}]') for _ in range(4)][-1]
    a["z"] = 9
    del a["x"]
    assert b == {"x": 3, "y": 4} and a == {"y": 2, "z": 9}
    assert loads('{"x":5,"y":6}') == {"x": 5, "y": 6}


def test_garbage_collection():
    d = loads('{"a": [{"b": []}]}')
    assert gc.is_tracked(d) and gc.is_tracked(d["a"]) and gc.is_tracked(d["a"][0]["b"])

    class Canary:
        alive = 0

        def __init__(self):
            Canary.alive += 1

        def __del__(self):
            Canary.alive -= 1

    gc.collect()
    for _ in range(20000):  # cycles made of nothing but parsed containers must still trigger collections
        d = loads('{"child": {}}')
        d["child"]["parent"] = d
        d["canary"] = Canary()
    del d
    assert Canary.alive < 15000
    gc.collect()
    assert Canary.alive == 0


def test_counts_stay_balanced():
    text = json.dumps(RECORDS)
    loads(text)
    gc.collect()
    before = gc.get_count()[0]
    for _ in range(200):
        loads(text)
    assert abs(gc.get_count()[0] - before) < 500


def leaked(fn, rounds=300):
    fn()
    gc.collect()
    before = sys.getallocatedblocks()
    for _ in range(rounds):
        fn()
    gc.collect()
    return sys.getallocatedblocks() - before


def test_no_leaks():
    g = Gen(5)
    docs = [g.document().encode() for _ in range(120)]
    bad = [g.corrupt(d) for d in docs]

    def run():
        for d in docs + bad:
            for x in (d, d.decode("utf-8", "replace")):
                try:
                    loads(x)
                except ValueError:
                    pass

    for _ in range(3):
        run()
    assert leaked(run, 20) < 400


def test_flush_releases_layouts():
    kept = [loads(json.dumps({f"k{j}_{i}": i for i in range(8)})) for j in range(3000) for _ in range(3)]
    assert _core._stats()["nodes"] <= 8192
    _core._clear_cache()
    assert _core._stats()["nodes"] == 0
    assert kept[0] == {f"k0_{i}": i for i in range(8)} and kept[-1] == {f"k2999_{i}": i for i in range(8)}


def test_tracemalloc():
    text = json.dumps(RECORDS)
    before = loads(text)
    tracemalloc.start()
    try:
        during = [loads(text) for _ in range(5)]
        assert tracemalloc.get_traced_memory()[0] > 10_000
    finally:
        tracemalloc.stop()
    assert before == during[0] == loads(text) == RECORDS
    del before, during


def test_tracemalloc_attributes_recycled_objects():
    text = "[" + ",".join(["[1.5]"] * 60) + "]"
    json.loads(text)        # leaves lists and floats to recycle
    tracemalloc.start()
    try:
        x = loads(text)
        blocks = sum(s.count for s in tracemalloc.take_snapshot().statistics("lineno") if s.traceback[0].filename == __file__)
    finally:
        tracemalloc.stop()
    assert len(x) == 60 and blocks >= 61 * 2 + 60


def test_threads():
    texts = [json.dumps([{f"{w}{i}": [i, str(i) * 5, i / 3] for i in range(12)}] * 20) for w in "abcdef"]
    want = [json.loads(t) for t in texts]
    errors = []

    def work(seed):
        r = random.Random(seed)
        for _ in range(300):
            i = r.randrange(len(texts))
            if loads(texts[i]) != want[i]:
                errors.append(i)
            try:
                loads(texts[i][: r.randrange(len(texts[i]))])
                errors.append("accepted a prefix")
            except ValueError:
                pass

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
    finally:
        sys.setswitchinterval(old)
    assert not errors


def test_every_string_length_and_offset():
    for pad in range(0, 40, 3):
        for n in range(0, 100):
            for odd in ("", "é", "日", "😀", "\n", '"'):
                s = "x" * n + odd + "y" * (n % 5)
                for data in (json.dumps([" " * pad, s]), json.dumps([" " * pad, s], ensure_ascii=False)):
                    assert loads(data) == loads(data.encode()) == [" " * pad, s]


def same_string(a, b):
    """Equal, and stored in the same way: with as many bytes per character, the same flags, and a zero at the end."""
    size, kind = sys.getsizeof(a), 1 if max(b, default="") < "\u0100" else 2 if max(b) < "\U00010000" else 4
    return type(a) is str and a == b and hash(a) == hash(b) and a.isascii() == b.isascii() and size == sys.getsizeof(b) and ctypes.string_at(id(a) + size - kind, kind) == bytes(kind)


ALPHABETS = ["abc xyz", "é", "aé", "abcdefghijklmnopé", "\x80\xff\xbf\xc0", "ab\u0100\u07ff", "\u0800\uffff\ud7ff\ue000", "aж", "жжжжжж ", "日本", "a日", "é日ж", "\U00010000\U0010ffff", "a😀", "é日😀a",
             "a" * 50 + "😀", *("word " * 100 + c for c in "é—😀"), "日" * 30 + "é", "\uff08\uff09\u3001a", "a\n", "é\n", "日\n\"", "😀\\\t", "a😀日é\n\\\"\r\b\f\t/", "\x7f\x80"]


@pytest.mark.parametrize("letters", ALPHABETS)
def test_strings_of_every_length_in_every_alphabet(letters):
    r = random.Random(letters)
    for n in [*range(1, 140), 255, 256, 257, 300, 511, 512, 513, 1000, 1023, 1024, 1025]:
        want = "".join(r.choices(letters, k=n))
        for text in json.dumps(want), json.dumps(want, ensure_ascii=False):
            assert same_string(loads(text), want) and same_string(loads(text.encode()), want)
            for other in "\u20ac", "\U0001f600":      # now the characters of a str have at least two bytes, or four
                doc = '["' + other + '",' + text + ',"' + other + '"]'
                assert same_string(loads(doc)[1], want) and same_string(loads(doc.encode())[1], want)


@pytest.mark.parametrize("letters", ALPHABETS)
def test_long_strings_in_every_alphabet(letters):
    r = random.Random(letters)
    text = "".join(r.choices(letters, k=30_000))
    size = len(text.encode()) / len(text)
    for n in [*range(int(8192 / size) - 8, int(8192 / size) + 8), *range(9000, 9033), 30_000]:     # LONG_TEXT, and all offsets in a block
        want = text[-n:]
        for data in json.dumps(want, ensure_ascii=False), json.dumps(want, ensure_ascii=False).encode():
            assert same_string(loads(data), want)
    assert same_string(loads(json.dumps(want)), want)


def small_buffers():
    """After a text of this size, the parser gives its buffers back and starts with small ones again."""
    loads('"' + "\\u0416" * 300_000 + '"')
    loads('"' + "\\n" * 2_200_000 + '"')


def outcome(data):
    try:
        return loads(data)
    except JSONDecodeError as e:
        return e.msg, e.pos, e.lineno, e.colno


@pytest.mark.parametrize("letter", ["é", "ж", "日", "😀"])
def test_long_texts_in_str_with_something_in_between(letter):
    """The parser looks at long plain stretches of a str only once: see HOLE in _core.c.  It does not do so with bytes."""
    r = random.Random(letter)
    for n in 511, 512, 700, 1100, 1700, 5000, 20_000:
        small_buffers()
        text = "".join(r.choices(letter * 3 + "abc ", k=n))
        for between in "", "\\n", '\\"', "\\\\", "\\u0416", "\\ud83d\\ude00", "\n", "\0", "\\x", "\\u12", '"', '",', '","', "\x80":
            for at in {0, 1, n // 3, r.randrange(n), n - 1, n}:
                s = text[:at] + between + text[at:]
                for doc in '["' + s + '",1]', '"' + s + '"', '"' + s, '{"' + s + '":[1],"b":"' + s + '"}', '[[1,"' + s + '"],[1,"' + s + '"],"' + s[:3000] + '",x]':
                    got = outcome(doc)
                    assert got == outcome(doc.encode())
                    ok, want = reference(doc)
                    assert not ok or identical(got, want)
        for doc in '["' + text + "\ud800" + text + '"]', "[1," + text + "]", text, "[" + "1234567," * n + text:
            with pytest.raises(JSONDecodeError):
                loads(doc)


@pytest.mark.parametrize("cut", [b"\xc3", b"\xe6\x97", b"\xf0\x9f", b"\xf0\x9f\x98", b"\x80", b"\xc0\xaf", b"\xed\xa0\x80"])
def test_broken_characters_in_front_of_plain_text(cut):
    """The parser skips longer stretches of ASCII without checking them."""
    for before in b"", "é".encode(), "日".encode():
        for n in range(135):
            for plain in b"", b"b" * 31, b"b" * 300, b"b" * 9000:
                raw = b"a" * n + before + cut + plain
                for data in b'"' + raw + b'"', b'"\\n' + raw + b'"', b'{"' + raw + b'":1}':
                    with pytest.raises(JSONDecodeError):
                        loads(data)
                if not plain or n < 5:
                    raw = b"a" * n + before + "é日😀".encode() + plain
                    assert same_string(loads(b'"' + raw + b'"'), raw.decode()) and same_string(loads(b'"\\n' + raw + b'"'), "\n" + raw.decode())


@pytest.mark.parametrize("first, second", [(b"\xc3", b"\xa9"), (b"\xe6", b"\x97\xa5"), (b"\xe6\x97", b"\xa5"), (b"\xf0\x9f", b"\x98\x80")])
def test_characters_torn_apart_by_plain_text(first, second):
    for n in range(260):
        for plain in b"b" * 128, b"b" * 256:
            for start in b"", "é".encode():
                raw = start + b"a" * n + first + plain + second + b"c" * 40
                for data in b'"' + raw + b'"', b'"\\n' + raw + b'"':
                    with pytest.raises(JSONDecodeError):
                        loads(data)


@pytest.mark.parametrize("letter", ["é", "ж", "日", "😀"])
@pytest.mark.parametrize("other", ["ж", "😀"])
def test_nothing_is_taken_from_the_document_before(letter, other):
    """Images of str have holes, in which there are leftovers: see HOLE in _core.c."""
    for run in 650, 700, 1000, 3000:
        for n in 0, 1, 31, 500, 700:
            want = "a" * n + letter * run + "b" * n
            loads('["' + other + '","' + "x" * 5000 + '"]')
            assert same_string(loads('["' + other + '","' + want + '"]')[1], want)
            loads('["' + other + '","' + "x" * 5000 + '"]')
            assert same_string(loads('["' + other + '","' + want + '\\n"]')[1], want + "\n")


@pytest.mark.parametrize("other", ["é", "ж", "😀"])
def test_long_ascii_texts_next_to_other_alphabets(other):
    r = random.Random(other)
    for n in 600, 700, 1300, 5000, 20_000:
        for letters in "abc ", "truefalsn 0123456789.,:[]{}", "xyz" + "0" * 200:
            text = "".join(r.choices(letters, k=n))
            want = [other, text, list(range(n)), {"k": text + other}, [text + "\n" + text, other + text, text]]
            for doc in json.dumps(want, ensure_ascii=False), json.dumps(want, ensure_ascii=False, separators=(",", ":")):
                for data in doc, doc.encode():
                    small_buffers() if n == 20_000 else None
                    got = loads(data)
                    assert identical(got, want) and same_string(got[1], text) and same_string(got[3]["k"], text + other) and same_string(got[4][0], text + "\n" + text)


@pytest.mark.parametrize("letters", ["abcdefg", "aé", "aж", "a日", "a😀日"])
def test_huge_strings(letters):
    r = random.Random(letters)
    for n in 2**20 - 1, 2**20, 2**20 + r.randrange(100), 1_500_000:
        want = "".join(r.choices(letters, k=1000)) * (n // 1000) + letters[0] * (n % 1000)
        for data in json.dumps(want, ensure_ascii=False), json.dumps(want, ensure_ascii=False).encode():
            got = loads(data)
            assert same_string(got, want)
            del got


@pytest.mark.parametrize("broken", [b"\xc3", b"\xe6\x97", b"\xf0\x9f\x98", b"\x80", b"\xc0\xaf", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\n", b"\\x", b"\\u12x4"])
def test_mistakes_in_huge_texts(broken):
    """Such texts are decoded in pieces: see text_in_pieces() in _core.c."""
    r = random.Random(broken)
    for letters in "a日", "é", "abc def 😀":
        text = "".join(r.choices(letters, k=999)) + "\\n"
        text = (text * (900_000 // len(text.encode()))).encode()
        assert same_string(loads(b'"' + text + b'"'), json.loads(b'"' + text + b'"'))
        for _ in range(8):
            at = r.randrange(len(text)) if r.random() < 0.7 else r.randrange(100) * 8128 + r.randrange(-40, 40)
            at = min(max(at, 0), len(text))
            while text[at : at + 1] and text[at] & 0xC0 == 0x80:    # not inside another character
                at += 1
            for data in b'"' + text[:at] + broken + text[at:] + b'"', b'"' + text + broken + b'"', b'"' + text + broken:
                with pytest.raises(JSONDecodeError):
                    loads(data)


ESCAPES = str.maketrans({"\n": "\\n", '"': '\\"', "\\": "\\\\", "/": "\\/", "\t": "\\t", "\r": "\\r", "\b": "\\b", "\f": "\\f"})


@pytest.mark.parametrize("letters", ["abcdefg ", "aé", "aж", "a日", "日ж", "a😀日"])
@pytest.mark.parametrize("line", [3, 200, 3000])
def test_simple_escapes_in_texts_of_all_sizes(letters, line):
    """Texts that are longer than HUGE_TEXT in _core.c take another route than the others."""
    r = random.Random(letters)
    want = "".join("".join(r.choices(letters, k=r.randrange(line))) + r.choice("\n\"\\/\t\r\b\f") for _ in range(60_000 // line))
    want *= 1_100_000 // len(want) + 1
    for size in *(r.randrange(100) for _ in range(20)), 5000, 60_000, 262_000 + r.randrange(200), *([1_048_400 + r.randrange(300)] if line == 200 else []):
        k = r.choice([r.randrange(40), r.randrange(40_000)])
        text = want[k : k + size]
        raw = text.translate(ESCAPES)
        for doc in f'["{raw}",1]', f'["{raw}","\\n\\\\\\"\\n\\/"]', f'["{raw}","\U0001f600"]':     # what follows can be in the same block, or widen the characters of a str
            for data in doc, doc.encode():
                if size > 100_000:
                    small_buffers()
                assert same_string(loads(data)[0], text)
        if 1000 < size < 1_000_000:     # and with something in it that ends the special route
            i = r.randrange(size)
            for odd, meaning in ("\\u0416", "Ж"), ("\\ud83d\\ude00", "😀"), ("\n", None), ("\\x", None), ('"', None), ("\\u12x", None):
                doc = '["' + text[:i].translate(ESCAPES) + odd + text[i:].translate(ESCAPES) + '",1]'
                got = outcome(doc)
                assert got == outcome(doc.encode()) and (type(got) is tuple if meaning is None else same_string(got[0], text[:i] + meaning + text[i:]))
            assert outcome('["' + raw + "\ud800" + '"]') == ("Unpaired surrogate in string starting at", 1, 1, 2)


@pytest.mark.parametrize("odd", ["é", "ж", "日", "😀", "\n", "\uffff"])
def test_an_unusual_character_at_every_position(odd):
    for n in range(100):
        for i in range(n + 1):
            want = "a" * i + odd + "b" * (n - i)
            for text in json.dumps(want), json.dumps(want, ensure_ascii=False):
                assert same_string(loads(text), want) and same_string(loads(text.encode()), want)


TOKENS = ["a", "u", "0", "f", " ", "abc", "hello world ", "u0041", "\\\\", '\\"', "\\/", "\\n", "\\t", "\\b", "\\f", "\\r", "\\u0041", "\\u000a", "\\u0000", "\\u00e9", "\\u00E9", "\\u007f", "\\u0080", "\\u00ff", "\\u0100", "\\u0430",
          "\\u4e2d", "\\uFFFF", "\\ud7ff", "\\uE000", "\\ud83d\\ude00", "\\uD83D\\uDE00", "\\udbff\\udfff", "\\ud800\\udc00", "\x7f"]
BROKEN = ["\\u12", "\\u12g4", "\\u", "\\x", "\\", "\\ud800", "\\udc00", "\\udc00\\ud800", "\\ud83d\\u0041", "\n", "\x1f", "\x00", "\\U0041", "\\u 041", "\\u-041", "\\u004\\u0041", '"', "\\ud83d\\\\ude00"]


@pytest.mark.parametrize("seed", range(4))
def test_random_escapes(seed):
    r = random.Random(seed)
    rejected = 0
    for _ in range(6000):
        tokens = r.choices(r.sample(TOKENS, r.randrange(1, 9)), k=1 + int(r.expovariate(1 / r.choice([2, 8, 30, 150]))))
        if r.random() < 0.3:
            tokens[r.randrange(len(tokens))] = r.choice(BROKEN)
        elif r.random() < 0.2:
            tokens[r.randrange(len(tokens))] = r.choice("éж日😀")
        text = '"' + "".join(tokens) + '"'
        ok, want = reference(text)
        for data in text, text.encode():
            if ok:
                assert same_string(loads(data), want), text
            else:
                with pytest.raises(ValueError):
                    loads(data)
        rejected += not ok
    assert 1000 < rejected < 3000


@pytest.mark.parametrize("comma", [",", ", "])
def test_lists_of_integers(comma):
    """They are read in blocks of 32 bytes: see int_run() in _core.c."""
    r = random.Random(comma)
    edges = [0, 1, 5, 6, 9, 10, 99, 100, 255, 256, 257, 999, 1000, 1023, 1024, 1025, 9999, 10**4, 10**5 - 1, 10**6 - 1, 10**7 - 1, 10**7, 10**8 - 1, 10**8, 2**30 - 1, 2**30, 2**64]
    for new in (lambda: r.randrange(10), lambda: r.randrange(256), lambda: r.randrange(-128, 128), lambda: r.randrange(10 ** r.randrange(1, 11)), lambda: r.choice([1, -1]) * r.choice(edges)):
        for n in *range(1, 70), 300, 5000, 20_000:
            want = [new() for _ in range(n)]
            text = "[" + comma.join(map(str, want)) + "]"
            for data in text, text.encode(), '["ж",' + text + "]", '{"a":' + text + ',"b":' + text + "}":
                assert identical(loads(data), json.loads(data))


@pytest.mark.parametrize("digits", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("comma", [",", ", "])
def test_anything_else_in_a_list_of_integers(comma, digits):
    odd = ["-0", "-1", "-7", "-", "--1", "00", "01", "-01", "0", "+1", "1.5", "-2.5e3", "1e2", "", " ", " 7", "7 ", "  7", "\t7", "7\n", "null", "true", "fals", '"x"', "[1]", "[]", "{}", "123456789",
           "-123456789", "12345678901", "1" * 30, "0x1", "1_0", "1]", "]", "]1", "1}", "1:", "\0", "\u0663", "1/", ",", "1,", ",1", "1 1", "1, 1", "1 ,1"]
    numbers = [str(10 ** (digits - 1) + i % 9) for i in range(40)]
    for token in odd:
        for at in range(40):
            text = "[" + comma.join([*numbers[:at], token, *numbers[at + 1 :]]) + "]"
            check(loads, text.encode(), "bytes")
            check(loads, text, "str")
    text = "[[" + comma.join(numbers) + "],1]"
    for end in range(len(text)):
        with pytest.raises(JSONDecodeError):
            loads(text[:end])


@pytest.mark.parametrize("comma", [",", ", "])
def test_lists_of_true_false_and_null(comma):
    """They are read in blocks as well: see literal_run() in _core.c."""
    names = {"true": True, "false": False, "null": None}
    for n in range(1, 7):
        for some in itertools.product(names, repeat=n):
            for before in range(0, 34, 1 if n < 5 else 7):
                text = "[" + " " * before + comma.join(some) + "]"
                assert loads(text) == [names[x] for x in some]
    r = random.Random(comma)
    for n in *range(7, 70), 300, 5000, 20_000:
        some = r.choices(list(names), k=n)
        for data in "[" + comma.join(some) + "]", ("[" + comma.join(some) + "]").encode(), '["ж",[' + comma.join(some) + "],1]":
            assert identical(loads(data), json.loads(data))
    odd = ["tru", "truE", "trie", "fals", "falsf", "fulse", "nul", "nall", "nulll", "nil", " true", "true ", "  null", "null\n", "truefalse", "true false", "", "1", "-2.5", '"true"', "[true]", "[]", "{}", "True", "None",
           "NaN", "\0", "t", "n", "true]", "]", "false}", "null:", "ж", "tr\u0436e", "true,", ",true", "/"]
    for token in odd:
        for at in range(30):
            some = r.choices(list(names), k=30)
            text = "[" + comma.join([*some[:at], token, *some[at + 1 :]]) + "]"
            check(loads, text.encode(), "bytes")
            check(loads, text, "str")
    for sign in '1-"[],:tx\0\t\n ':       # instead of the space, or in addition
        for at in range(1, 30):
            text = "[" + comma.join(some[:at]) + "," + sign + comma.join(some[at:]) + "]"
            check(loads, text.encode(), "bytes")
    text = "[[" + comma.join(some) + "],1]"
    for end in range(len(text)):
        with pytest.raises(JSONDecodeError):
            loads(text[:end])


def test_texts_that_come_again():
    """Those of 8 to 31 characters may be shared: see known_str() in _core.c."""
    r = random.Random(8)
    for n in range(6, 36):
        text = "".join(r.choices("abcdefgh", k=n))
        texts = [text, text[:-1], text + "z", *(text[:i] + "X" + text[i + 1 :] for i in range(n))]     # many have the same beginning and end
        for share in 1, 4, len(texts):
            rows = [{"status": t, "tags": [t, texts[i % share]], "n": i} for i, t in enumerate(r.choices(texts[:share], k=400))]
            for data in json.dumps(rows), json.dumps(rows).encode(), json.dumps([*rows, "ж"], ensure_ascii=False):
                got = loads(data)
                assert identical(got[:400], rows) and all(same_string(a["status"], b["status"]) for a, b in zip(got, rows))
                del got
    rows = loads('[{"s":"completed"},{"s":"completed"},{"s":"completed"}]')
    assert rows[0]["s"] is rows[2]["s"]


def test_floats_round_correctly():
    r = random.Random(11)
    for _ in range(60000):
        x = r.choice([r.uniform(-1e3, 1e3), r.random() * 10.0 ** r.randrange(-320, 308), math.ldexp(r.getrandbits(53), r.randrange(-1070, 960))])
        assert loads(repr(x)) == x
        t = f"{r.randrange(10 ** r.randrange(1, 20))}.{r.randrange(10 ** r.randrange(1, 22))}e{r.randrange(-30, 30)}"
        assert loads(t) == float(t), t
    for e in range(-1074, 1023, 7):  # halfway cases, spelled out exactly
        lo = math.ldexp(1, e)
        mid = (int(lo * 2) + 1) if e > 60 else None
        if mid:
            assert loads(str(mid) + ".0") == float(mid)


def test_import_again():
    code = "import sys, jetjson as a; x = a.loads('[{\"a\":1}]'*1); [sys.modules.pop(m) for m in list(sys.modules) if m.startswith('jetjson')]; import jetjson as b; assert a is not b and a.loads('[1]') == b.loads('[1]') == [1]; del a; assert b.loads('{\"k\":[1.5]}') == {'k': [1.5]}; print('fine')"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "fine", out.stderr


@pytest.mark.parametrize("kind", ["isolated", "legacy"])
def test_subinterpreters_are_refused(kind):
    code = f"""
import _interpreters as i
for _ in range(3):
    n = i.create("{kind}")
    e = i.exec(n, "import jetjson")
    assert e and e.type.__name__ == "ImportError", e
    i.destroy(n)
    import jetjson
    assert jetjson.loads('{{"a":[1]}}') == {{"a": [1]}}
print("fine")"""
    assert run_python(code) == "fine"


def test_unexecuted_module_object():
    module = importlib.util.module_from_spec(importlib.util.find_spec("jetjson._core"))
    del module
    gc.collect()
    assert loads("[1]") == [1]


@pytest.mark.parametrize("text", [json.dumps(RECORDS[:3]), json.dumps([{"ключ номер один длинный": i, "k" * 40: [i]} for i in range(4)], ensure_ascii=False), '{"a":{"b":[1.5,"xyzxyzxyzxyz"]},"a":2}', '["\\u00e9\\n", "日本"]',
                                  json.dumps([*range(2000, 2100), *range(-50_000, -49_900)]), json.dumps([{"state": "waiting for %d" % (i % 3)} for i in range(9)])])
def test_out_of_memory(text):
    capi = pytest.importorskip("_testcapi")
    gc.collect()
    blocks = sys.getallocatedblocks()
    for data in (text, text.encode()):
        want, failed = json.loads(text), 0
        for warm in (0, 1, 3):
            for i in range(1, 80):
                _core._clear_cache()
                for _ in range(warm):
                    loads(data)
                capi.set_nomemory(i, i + 1)
                try:
                    got = loads(data)
                except MemoryError:
                    got, failed = want, failed + 1
                finally:
                    capi.remove_mem_hooks()
                assert got == want
                assert loads(data) == want
        assert failed
    del want, got
    _core._clear_cache()
    gc.collect()
    assert sys.getallocatedblocks() - blocks < 50       # nothing is left of the failed attempts


EVICTION = RAW_HASH + """
import _testcapi
r = random.Random(5)
def key(n):     # all belong into the same slot of the parser's table of known keys
    while True:
        k = bytes(r.choices(b"abcdefghijklmnopqrstuvwxyz", k=n))
        if raw_hash(k) >> 55 == 77:
            return k
outer, others = key(24), [key(30) for _ in range(6)]
inner = b"{" + b",".join(b'"' + k + b'":1' for k in others) + b"}"
doc = b'{"zz":0,"' + outer + b'":[' + b",".join([inner, b'{"x":1}'] * 3) + b"]}"
want = json.loads(doc)
for i in range(1, 400):
    _core._clear_cache()
    loads(b'{"zz":0,"' + outer + b'":0}')
    loads(b'{"' + outer + b'":0,"zz":0}')
    for k in others:
        loads(b'{"' + k + b'":0}')
    _testcapi.set_nomemory(i, i + 1)
    try:
        got = loads(doc)
    except MemoryError:
        got = want
    finally:
        _testcapi.remove_mem_hooks()
    assert got == want
print("fine")
"""


def test_out_of_memory_while_a_known_key_is_replaced():
    """... by another one, while the array under the old key is still open."""
    pytest.importorskip("_testcapi")
    assert run_python(EVICTION, PYTHONHASHSEED="0") == "fine"


IMPORT = """
import _imp, _testcapi, glob, importlib.util, json, os
folder = importlib.util.find_spec("jetjson").submodule_search_locations[0]
path, = [f for f in glob.glob(os.path.join(folder, "_core*")) if f.endswith((".pyd", ".so"))]
spec = importlib.util.spec_from_file_location("_core", path)
for failed in range(100):
    module = importlib.util.module_from_spec(spec)
    _testcapi.set_nomemory(failed + 1, failed + 2)
    try:
        _imp.exec_dynamic(module)
        break
    except MemoryError:
        pass
    finally:
        _testcapi.remove_mem_hooks()
else:
    raise AssertionError("it never succeeds")
assert failed > 5 and module.loads("[1]") == [1]
print("fine")
"""


def test_out_of_memory_during_import():
    """... is not a reason to say that this build is for another version of Python."""
    pytest.importorskip("_testcapi")
    assert run_python(IMPORT) == "fine"


def test_random_documents():
    g = Gen(2026)
    for _ in range(1500):
        d = g.document().encode()
        check(loads, d, "bytes")
        check(loads, d.decode(), "str")
