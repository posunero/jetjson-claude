"""Check about 17,000 small documents, each with the verdict that RFC 8259 demands.

    python tests/conformance.py [vectors.jsonl or .jsonl.xz]

vectors.jsonl.xz has one JSON object per line: name, hex (the document), expect (accept, reject, or either where the
RFC leaves it open) and why.  Most were generated for this project: every kind of token and error at every offset
around the ends of SIMD blocks.  Some hundred come from JSONTestSuite and from the tests of CPython, see NOTICE.txt.
Accepted documents must also give exactly the value that the standard library gives.
"""
import json
import lzma
import os
import sys

from fuzz import identical
from jetjson import loads

VECTORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vectors.jsonl.xz")


def outcome(data):
    try:
        return "accept", loads(data)
    except ValueError as e:
        return "reject", e


def run(path=VECTORS):
    """Returns the number of vectors by expected verdict, and a list of failures."""
    count, bad = {"accept": 0, "reject": 0, "either": 0}, []
    with (lzma.open if path.endswith(".xz") else open)(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            v = json.loads(line)
            raw = bytes.fromhex(v["hex"])
            forms = [raw, bytearray(raw)]
            try:
                forms.append(raw.decode("utf-8"))
            except UnicodeDecodeError:
                pass
            count[v["expect"]] += 1
            for data in forms:
                for _ in range(2):
                    got, value = outcome(data)
                    if v["expect"] != "either" and got != v["expect"]:
                        bad.append((v["name"], type(data).__name__, "expected " + v["expect"], repr(value)[:80], v["why"][:80]))
                    elif v["expect"] == "accept" and not identical(value, json.loads(raw)):
                        bad.append((v["name"], type(data).__name__, "wrong value", repr(value)[:80], repr(json.loads(raw))[:80]))
    return count, bad


if __name__ == "__main__":
    sys.set_int_max_str_digits(0)
    count, bad = run(*sys.argv[1:])
    print(count, "vectors;", len(bad), "failures")
    for b in bad[:20]:
        print("  ", *b, sep=" | ")
    sys.exit(bool(bad))
