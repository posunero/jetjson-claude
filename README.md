# jetjson

A very fast JSON parser for CPython 3.14 (from 3.14.5 on) and 3.15, on x86-64.

```python
import jetjson

jetjson.loads(b'{"id": 7, "tags": ["a", "b"]}')   # {'id': 7, 'tags': ['a', 'b']}
jetjson.load(open("data.json", "rb"))
```

`loads` takes `str`, or UTF-8 as `bytes`, `bytearray` or `memoryview`, and returns ordinary `dict`, `list`, `str`, `int`,
`float`, `bool` and `None`. Errors are `json.JSONDecodeError` with the usual attributes (`msg`, `doc`, `pos`, `lineno`,
`colno`). For trailing commas, malformed numbers and bad escapes, message and position can differ from those of `json`. An
integer of more than 4,300 digits raises a plain `ValueError`, as in `json`.

## Speed

Measured with the official Windows build of Python 3.15.3, on one performance core of an Intel Core i7-12800H, against the
releases that were current in December 2026: orjson 3.13.0, ssrjson 0.0.27, jiter 0.21.0, msgspec 0.23.0 and the `json`
module of the standard library. All of them were called with their default options. The input is `bytes` where nothing else
is said.

The numbers are best cases, not averages. Those about files and in the tables come from the fastest round of three runs,
the others from two runs, and the search, the integers of 40 digits and the efficiency cores from one. Runs were repeated
when other programs used the same core, or three or more cores in all. When everything was measured a second time, the
leads changed by 1 to 2% in the median, but in one case out of 28 by 10 to 18%. Where two libraries are within 1% of each
other, this is called a tie.

**A different document every time** (`benchmarks/scenarios.py --libs jetjson,orjson,ssrjson,jiter,msgspec,json`). A round
parses 600 different documents (7,200 small ones where the keys are new). jetjson starts every round without having learned
anything, but uses what it learns on the way:

| MB/s, higher is better | jetjson | orjson | ssrjson | jiter | msgspec | json | jetjson vs. best other |
|---|---:|---:|---:|---:|---:|---:|---:|
| records with a fixed schema | **1171** | 488 | 565 | 360 | 459 | 191 | 2.1x |
| the same, a quarter of the fields missing at random | **570** | 387 | 459 | 320 | 383 | 179 | 1.2x |
| the same, keys in random order | **602** | 320 | 379 | 250 | 300 | 154 | 1.6x |
| keys never seen before in every document | **508** | 203 | 259 | 211 | 213 | 114 | 2.0x |
| objects used as maps from unique ids | **620** | 263 | 291 | 202 | 223 | 164 | 2.1x |
| ten kinds of events, mixed | **710** | 256 | 287 | 248 | 247 | 117 | 2.5x |
| arrays of floats with 15 to 17 digits | **750** | 556 | 624 | 411 | 381 | 76 | 1.2x |
| text in many scripts, with escapes | **1030** | 448 | 508 | 269 | 341 | 181 | 2.0x |
| records, all results kept in memory | **972** | 366 | 382 | 315 | 382 | 176 | 2.5x |
| records, every value read afterwards | **522** | 288 | 312 | 249 | 289 | 153 | 1.7x |
| records, a new key added to each afterwards | **911** | 473 | 542 | 353 | 445 | 191 | 1.7x |

The lead is similar for indented documents (1.3 to 2.6x). Switching the garbage collector off matters only where all
results are kept in memory (3.5x instead of 2.5x); in the other scenarios no collection ever happens. For `str` input
the lead is also similar (1.2 to 2.5x), except for text in other alphabets and for long strings, which ssrjson reads much
faster from `str` than from `bytes`: in the scenario with text it is 1.4x instead of 2.0x.

**What JSON is used for** (`benchmarks/kinds.py`): 48 kinds of data, made up at random in the shape of log lines, URLs,
source code, chats, embeddings, order books, texts in several languages up to the length of a book, and so on. Given
`bytes`, jetjson was the fastest on 47, with up to 3.4 times the speed of the best of the others (1.8 times in the
geometric mean), and tied with ssrjson on one (“messages one emoji”). Given `str`, it was the fastest on 47, with up to
3.3 times the speed (1.5 times in the geometric mean), and lost one (“one line one é”, where ssrjson was 3% faster).

**The same file over and over** (`benchmarks/documents.py`). This is how JSON parsers are usually compared, but it
flatters jetjson, which then knows every object layout in advance:

| MB/s, higher is better | jetjson | orjson | ssrjson | jiter | msgspec | json | jetjson vs. best other |
|---|---:|---:|---:|---:|---:|---:|---:|
| twitter.json, 632 KB | **3042** | 633 | 753 | 644 | 532 | 213 | 4.0x |
| canada.json, 2.3 MB | **862** | 418 | 440 | 344 | 358 | 80 | 2.0x |
| citm_catalog.json, 1.7 MB | **2530** | 745 | 737 | 642 | 648 | 263 | 3.4x |
| github.json, 68 KB | **3707** | 1039 | 1393 | 1078 | 979 | 517 | 2.7x |
| apache.json, 126 KB | **2600** | 610 | 971 | 863 | 789 | 468 | 2.7x |
| instruments.json, 194 KB | **3372** | 625 | 928 | 677 | 643 | 326 | 3.6x |
| mesh.json, 752 KB | **933** | 447 | 573 | 449 | 427 | 144 | 1.6x |
| 2,000 times `true` or `null`, 12 KB | **2744** | 1669 | 2652 | 1165 | 839 | 594 | 1.0x |
| one tweet, 5 KB | **3890** | 1040 | 1098 | 899 | 851 | 390 | 3.5x |
| user record, 278 bytes | **1247** | 401 | 528 | 417 | 410 | 110 | 2.4x |
| tiny message, 18 bytes | **385** | 151 | 229 | 178 | 188 | 17 | 1.7x |

The first two files are from the source package of jiter, the next seven from that of ssrjson (folder `bench`;
citm_catalog.json is `ctm.json` there), and the last two are made up. On six more (a document of 10 MB, twitter.json and
canada.json with other spacing, and three messages of 114 to 188 bytes), jetjson led by 2.1 to 4.0x. Given as `str`, it
led by 1.1 to 3.4x on these 17 files, for instance by 3.0x on twitter.json and by 2.5x on citm_catalog.json.

Four of the files in the table, and three of the others, have so many dicts and lists that every call of the other libraries
includes a garbage collection, while jetjson puts it off (see below). With the collector switched off, the lead is
3.3x on twitter.json, 1.5x on canada.json, 2.6x on citm_catalog.json and 1.4x on mesh.json,
and 1.7 to 3.6x on the six others.

**Looking for documents on which another library wins** (`benchmarks/search.py --shapes 300 --seed 4711`). Among 300
kinds of documents with randomly chosen properties, jetjson was the fastest on 296, and in the median 1.8 times as fast
as the best of the others. Of the 209 given as `bytes` it lost none, and of the 91 given as `str` it lost two (there
ssrjson was up to 19% faster). Two were ties.

### What these numbers do not say

- **Not every library was measured.** The two that matter most are braced 0.0.1 (released three days before these
  measurements; it uses the same main idea, and its author reports 1.6 times the speed of orjson on Linux servers, 1.8
  times on four well-known files) and fastsimdjson 2.4.0 (its authors measured 1.3 times the speed of orjson with version
  2.0.1, and in another project's comparison it was ahead of ssrjson for larger `bytes` documents). Also missing: oxjson,
  pyrjson, esjson, nbjson and meteorjson.
- jetjson was tuned on these scenarios, files and kinds of data. Of the others, ssrjson is compiled with a profile taken
  from most of the same files, and jiter's build recipe uses three of them; the scenarios and kinds of data were made up for
  this project. Only the random shapes of the last test were new to jetjson too, but it had been tuned on others from the
  same generator.
- A program that parses a single small document gains nothing: jetjson then has everything to learn, and is ahead from
  the second or third document of a kind on. When it had to forget everything before every call, it took 7.5
  microseconds for one tweet, and ssrjson 4.4; on the files of more than 100 KB it was still 1.7 to 3.5 times as fast as
  the best of the others.
- The numbers come from the performance cores of a single computer. On its efficiency cores, jetjson was the fastest on
  45 of the 48 kinds of data given `bytes` and on 41 given `str`; at worst, ssrjson was 21% faster (“one line japanese”
  as `bytes`). Other processors, and Linux, may rank the libraries differently.
- Slower libraries are not in the tables: pysimdjson 8.0.0, ujson 6.1.0, python-rapidjson 1.26, pydantic-core 2.50.5 and
  simplejson 4.3.0 were slower than orjson in 27 of the 28 tests with different documents and with files (11 and 17),
  and jetjson was 1.9 to 7.3 times as fast as the best of them.
- The numbers say nothing about parsers in other languages. Those do not create Python objects, which is most of the
  work here.
- Only complete documents were compared. pysimdjson can also leave them unconverted and look up single values. In a
  program that needs only one value from each document, that was 0.8 to 2.5 times as fast as jetjson, which always
  converts everything.
- Only plain dicts and lists were compared. msgspec and ssrjson can also decode directly into classes. For the records in the
  first table, jetjson was 2.3 times as fast as msgspec with `Struct` types (and `gc=False`), which also checks the types.
- Integers beyond 64 bits are parsed exactly. orjson and ssrjson turn them into rounded floats, which was 1.4 and 1.6
  times as fast for integers of 40 digits.
- A call that creates more than about 2,000 dicts and lists makes a garbage collection due. After a call of the other
  libraries, Python runs it at once. jetjson only asks for it when it is called again. So a loop that drops every result at
  once, like most benchmarks, is spared it, and one that only collects the results gets by with about half as many. But if
  the program creates containers of its own while it works with a result (a generator or a comprehension is enough), Python
  runs the collection then. For such programs the leads with the collector switched off are the better guide.

## Install

```
pip install dist/jetjson-0.1.0-cp315-cp315-win_amd64.whl     # or cp314
pip install .                                                # from source; needs a C compiler
```

The wheels are built with Clang from the PyPI package `ziglang`, and all numbers above are for them; `setup.py` tells how.
Microsoft's compiler works too, but makes jetjson about 5% slower on average, and up to 35% slower on some kinds of
data.

## Why it is fast

Most of the time in a Python JSON parser goes into making Python objects, not into reading JSON.

1. **Layout prediction.** Real JSON repeats a few object layouts: the same keys in the same order. A layout is normally
   learned when it is met for the second time. From then on the parser compares the next 32 bytes with the exact text it
   expects, instead of finding, hashing and looking up each key. That makes up a good part of the lead, but not all of
   it: with it switched off in the source code, jetjson was still the fastest in all 11 tests with different documents,
   on average 1.5 instead of 1.8 times as fast as the best of the others, and on all 17 files, on average 1.6 instead of
   2.5 times.
2. **Shared key tables.** Objects with the same keys become dicts that share one key table, the way CPython stores
   instance attributes (PEP 412). Such a dict only stores its values, so it is made faster, and with up to 30 keys the
   dict itself takes a third to two thirds less memory (whole results: often 20 to 45% less, up to 60% for rows of many
   numbers). Objects with optional or shuffled fields share a table with all the keys seen in that place, if there are no
   more than 30 and the objects have a good part of them.
3. **Inline object creation**, with the same steps CPython uses internally, but without the function calls.
4. **SIMD** (AVX2) for strings, whitespace and digits. UTF-8 and escapes are decoded in blocks of 32 bytes, almost without
   branches on the text, so mixtures of alphabets cost little extra. (Plain ASCII is still several times as fast.) `bytes`
   and ASCII `str` are read in place, except for about one in 64 whose end is too close to the end of a memory page; anything
   else is copied first, which takes temporary memory of up to 1.5 times its length. Long strings with escapes, long lists
   and large objects take some as well; in the worst cases that we could construct it was 12 to 21 times the length of the
   document.
5. **Knowing when not to.** Objects used as dictionaries, with keys that never repeat, are recognised and parsed without
   trying to learn anything from them.

## Differences from the standard library

- jetjson follows the grammar of RFC 8259, so unlike `json` it rejects `NaN` and `Infinity`. (A number too large for a
  float becomes `inf`, as in `json`.) It also rejects what the RFC leaves to the parser: unpaired surrogates and more than
  1024 levels of nesting.
- `bytes` must be UTF-8 without a byte order mark. `json` also takes one, and UTF-16 and UTF-32. Windows PowerShell 5.1
  writes such files; open them with `encoding="utf-8-sig"` or `"utf-16"`. (jetjson's message is "Expecting value" at the
  first character.) Invalid UTF-8 is a `JSONDecodeError` too, where `json` raises `UnicodeDecodeError`.
- It has no hooks (`object_hook`, `parse_float`, ...) and does not write JSON.
- Integers of any size are exact, subject to `sys.set_int_max_str_digits`.

The dicts are real dicts, but like an instance's `__dict__` they share their keys until changed:

- Adding a new key converts that one dict to an ordinary one, which takes extra time once. CPython then leaves it room to
  grow, so it can take up to 1.9 times the memory of the same dict from `json`. `{**row, "new": 1}` makes one of normal size.
- Code that adds and removes keys *while iterating over the same dict*, which Python does not define, may skip keys where
  another dict would raise a `RuntimeError`.

## Limits

- It relies on CPython internals. On import it compares the most important internal structures with those it was built for
  and raises `ImportError` if they differ. That cannot catch every change, so a new Python release may need a new build.
- It needs a CPU with AVX2 (Intel Core since 2013, AMD since 2015), and the regular build of CPython, not the free-threaded
  one.
- It works in the main interpreter only, not in subinterpreters.
- Between calls it keeps learned layouts, known keys, some short strings and buffers: usually some hundred kilobytes, rarely
  more than a few megabytes (about 48 MB in the worst case we could construct). Scattered as they are, these leftovers can
  keep most of the memory of a large result that has been dropped from going back to the operating system; Python reuses
  it for other objects. After a document of more than 16 MB everything is forgotten.
- It has been tested on Windows only. The code is not specific to Windows, but nobody has tried it elsewhere.

## Tests and benchmarks

```
pytest                                          # needs jetjson installed
python tests/fuzz.py --seconds 60 --jobs 8      # differential fuzzing against the standard library

pip install orjson ssrjson jiter msgspec        # the benchmarks compare with those that are installed
python benchmarks/documents.py FILE...          # your own files
python benchmarks/scenarios.py                  # streams of different documents, including unfavourable ones
python benchmarks/kinds.py                      # what JSON is used for in practice
python benchmarks/search.py --shapes 200        # random document shapes: look for ones that another library parses faster
python benchmarks/micro.py                      # one kind of value at a time
```

Building with `JETJSON_CFLAGS=-DJETJSON_GUARD` in the environment (Windows) puts a copy of every input in front of an
inaccessible page, 64 bytes away, which is as far as the parser may read, so that reading further crashes.
`PYTHONMALLOC=debug` works too and finds writes outside of objects.

## License

MIT, see [LICENSE](LICENSE). Some of the test data comes from other projects, see [tests/NOTICE.txt](tests/NOTICE.txt).
