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

**In short:** with a different document every time, jetjson was 1.1 to 2.0 times as fast as the best of the other
libraries, and 1.3 to 2.7 times as fast as orjson. Part of this lead comes from predicting the keys of objects, which
braced does too. With the prediction switched off, jetjson still beat all the others in the 28 tests of the two tables
and the six other files (1.2 to 2.1 times as fast as the best of them), except for braced, which was then faster in 16
of them.

Measured with the official Windows build of Python 3.15.3, on one performance core of an Intel Core i7-12800H, against the
releases that were current in December 2026: braced 0.0.2, orjson 3.13.0, ssrjson 0.0.27, fastsimdjson 2.4.0, jiter 0.21.0,
msgspec 0.23.0 and the `json` module of the standard library. All of them were called with their default options. The input
is `bytes` where nothing else is said.

The numbers are best cases, not averages. Those about files and in the tables come from the fastest round of two or
three runs, the others from two runs, and the search, the single kinds of values and the efficiency cores from one. Runs
were repeated when other programs used the same core, or three or more cores in all, or when the core ran at less than
3.1 of its 4.7 GHz on average. (In the runs that count it ran at 3.1 to 4.1 GHz.) In a second measurement of the 28
tests of the two tables and the six other files, the lead over orjson differed by 3% in the median and by 21% at most.
Where two libraries are within 1% of each other, this is called a tie.

**A different document every time** (`benchmarks/scenarios.py`). A round parses 600 different documents (7,200 small
ones where the keys are new). jetjson starts every round without having learned anything, but uses what it learns on the
way. (braced learns as well, but cannot be told to forget, so from the second round on it has met the documents before.)

| MB/s, higher is better | jetjson | braced | orjson | ssrjson | fastsimdjson | jiter | msgspec | json | jetjson vs. best other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| records with a fixed schema | **1125** | 854 | 445 | 507 | 393 | 347 | 425 | 177 | 1.3x |
| the same, a quarter of the fields missing at random | **509** | 384 | 360 | 416 | 317 | 287 | 347 | 160 | 1.2x |
| the same, keys in random order | **552** | 373 | 297 | 356 | 266 | 239 | 281 | 142 | 1.5x |
| keys never seen before in every document | **467** | 229 | 184 | 232 | 195 | 188 | 204 | 102 | 2.0x |
| objects used as maps from unique ids | **542** | 262 | 240 | 276 | 235 | 186 | 206 | 147 | 2.0x |
| ten kinds of events, mixed | **646** | 502 | 237 | 270 | 250 | 240 | 227 | 105 | 1.3x |
| arrays of floats with 15 to 17 digits | **667** | 634 | 509 | 581 | 460 | 395 | 350 | 73 | 1.1x |
| text in many scripts, with escapes | **958** | 552 | 425 | 487 | 378 | 265 | 325 | 173 | 1.7x |
| records, all results kept in memory | **906** | 674 | 346 | 374 | 422 | 298 | 362 | 158 | 1.3x |
| records, every value read afterwards | **485** | 395 | 270 | 289 | 242 | 225 | 272 | 140 | 1.2x |
| records, a new key added to each afterwards | **834** | 662 | 432 | 499 | 372 | 335 | 418 | 176 | 1.3x |

The lead is similar for indented documents (1.1 to 2.2x). Switching the garbage collector off matters only where all
results are kept in memory (1.7x instead of 1.3x); in the other scenarios no collection ever happens. For `str` input
the lead is also similar (1.1 to 2.2x), except for text in other alphabets and for long strings, which ssrjson reads much
faster from `str` than from `bytes`: in the scenario with text it is 1.5x instead of 1.7x.

**What JSON is used for** (`benchmarks/kinds.py`): 48 kinds of data, made up at random in the shape of log lines, URLs,
source code, chats, embeddings, order books, texts in several languages up to the length of a book, and so on. Given
`bytes`, jetjson was the fastest on 46, with up to 3.3 times the speed of the best of the others (1.6 times in the
geometric mean), and lost two (“messages one emoji”, where ssrjson was 2% faster and “columns”, where braced was 1%
faster). Given `str`, it was the fastest on 44, with up to 2.9 times the speed (1.4 times in the geometric mean), tied
with braced or ssrjson on three (“one line one é”, “one line russian” and “columns”) and lost one (“base64 1 MB”, where
braced was 3% faster).

**One kind of value at a time** (`benchmarks/micro.py`): on lists and objects with values of a single kind, jetjson was
the fastest in 20 of 23 tests, with up to 2.6 times the speed of the best of the others. It lost with integers of about
40 digits (ssrjson was 95% faster), strings of 1 to 15 characters that are all different (braced was 21% faster) and
floats with 15 to 17 digits (braced was 2% faster).

**The same file over and over** (`benchmarks/documents.py`). This is how JSON parsers are usually compared, but it
flatters jetjson, which then knows every object layout in advance:

| MB/s, higher is better | jetjson | braced | orjson | ssrjson | fastsimdjson | jiter | msgspec | json | jetjson vs. best other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| twitter.json, 632 KB | **2379** | 1282 | 500 | 636 | 754 | 521 | 425 | 167 | 1.9x |
| canada.json, 2.3 MB | **731** | 616 | 364 | 380 | 468 | 310 | 308 | 67 | 1.2x |
| citm_catalog.json, 1.7 MB | **2241** | 1539 | 651 | 637 | 1037 | 587 | 566 | 234 | 1.5x |
| github.json, 68 KB | **2962** | 1995 | 870 | 1112 | 1245 | 894 | 782 | 402 | 1.5x |
| apache.json, 126 KB | **2138** | 1485 | 501 | 791 | 820 | 704 | 661 | 394 | 1.4x |
| instruments.json, 194 KB | **2847** | 1766 | 544 | 811 | 833 | 640 | 553 | 278 | 1.6x |
| mesh.json, 752 KB | **885** | 716 | 395 | 447 | 534 | 385 | 380 | 133 | 1.2x |
| 2,000 times `true` or `null`, 12 KB | **2922** | 1849 | 1431 | 2180 | 1176 | 968 | 727 | 502 | 1.3x |
| one tweet, 5 KB | **3344** | 1910 | 788 | 865 | 1172 | 823 | 647 | 326 | 1.8x |
| user record, 278 bytes | **1338** | 925 | 399 | 525 | 457 | 437 | 397 | 103 | 1.4x |
| tiny message, 18 bytes | **363** | 291 | 145 | 214 | 168 | 175 | 178 | 17 | 1.2x |

The first two files are from the source package of jiter, the next seven from that of ssrjson (folder `bench`;
citm_catalog.json is `ctm.json` there), and the last two are made up. On six more (a document of 10 MB, twitter.json and
canada.json with other spacing, and three messages of 114 to 188 bytes), jetjson led by 1.2 to 1.8x. Given as `str`, it
led by 1.1 to 3.1x on these 17 files, for instance by 3.1x on twitter.json and by 2.4x on citm_catalog.json.

Four of the files in the table, and three of the others, have so many dicts and lists that every call of most libraries
includes a garbage collection, while jetjson and fastsimdjson put it off (see below). With the collector switched off,
the lead is 1.8x on twitter.json, 1.1x on canada.json, 1.4x on citm_catalog.json and 1.3x on mesh.json, and 1.1 to 1.8x
on the six others.

**Looking for documents on which another library wins** (`benchmarks/search.py --shapes 300 --seed 9753`). Among 300
kinds of documents with randomly chosen properties, jetjson was the fastest on 293, and in the median 1.4 times as fast
as the best of the others. Of the 207 given as `bytes` it lost four (there braced or jiter or ssrjson was up to 3%
faster), and of the 93 given as `str` it lost two (there ssrjson was up to 37% faster). One was a tie.

### What these numbers do not say

- Slower libraries are not in the tables: pysimdjson 8.0.0, ujson 6.1.0, python-rapidjson 1.26, pydantic-core 2.50.5,
  simplejson 4.3.0, esjson 0.3.0, nbjson 2026.12.20 and meteorjson 3.13.0. In the 28 tests of the two tables and the six
  other files, jetjson was 1.3 to 5.1 times as fast as the best of these. oxjson 0.4.3 and pyrjson 0.4.0 have no package
  for Python 3.15; on 3.14.11, jetjson was 1.0 to 3.3 times as fast as the better one of them. cysimdjson and yyjson
  were not measured, as they have no ready-made package for Windows.
- jetjson was tuned on these scenarios, files and kinds of data, the last time after a comparison with braced and
  fastsimdjson. Of the others, ssrjson is compiled with a profile taken from most of the same files, and jiter's build
  recipe uses three of them; the scenarios and kinds of data were made up for this project. Only the random shapes of
  the last test were new to jetjson too, but it had been tuned on others from the same generator.
- A program that parses a single small document gains nothing: jetjson then has everything to learn. With small
  documents it is ahead of all the others only from about the fourth of a kind on. When it had to forget everything
  before every call, it took 7.9 microseconds for one tweet, and fastsimdjson 4.3; on the files of more than 100 KB it
  was still 1.5 to 3.7 times as fast as the best of the others. (Without braced, which learns too but cannot be made to
  forget.)
- The numbers come from the performance cores of a single computer. On its efficiency cores, jetjson was the fastest on
  45 of the 48 kinds of data given `bytes` and on 39 given `str`; at worst, ssrjson was 25% faster (“one line russian”
  as `str`). Other processors, and Linux, may rank the libraries differently.
- The numbers say nothing about parsers in other languages. Those do not create Python objects, which is most of the
  work here.
- Only complete documents were compared. pysimdjson can also leave them unconverted and look up single values. In a
  program that needs only one value from each document, that was 0.9 to 2.0 times as fast as jetjson, which always
  converts everything.
- Only plain dicts and lists were compared. msgspec and ssrjson can also decode directly into classes. For the records in the
  first table, jetjson was 1.9 times as fast as msgspec with `Struct` types (and `gc=False`), which also checks the types.
- Integers beyond 64 bits are parsed exactly. orjson and ssrjson turn them into rounded floats, which was 1.8 and 2.0
  times as fast for integers of 40 digits.
- A call that creates more than about 2,000 dicts and lists makes a garbage collection due. After a call of the other
  libraries, except fastsimdjson, Python runs it at once. jetjson only asks for it when it is called again. So a loop
  that drops every result at once, like most benchmarks, is spared it, and one that only collects the results gets by
  with about half as many. But if the program creates containers of its own while it works with a result (a generator or
  a comprehension is enough), Python runs the collection then. For such programs the leads with the collector switched
  off are the better guide.

## Install

```
pip install dist/jetjson-0.2.0-cp315-cp315-win_amd64.whl     # or cp314
pip install .                                                # from source; needs a C compiler
```

The wheels are built with Clang from the PyPI package `ziglang`, and all numbers above are for them; `setup.py` tells how.
Microsoft's compiler works too, but makes jetjson about 4% slower on average, and up to 27% slower on some kinds of
data.

## Why it is fast

Most of the time in a Python JSON parser goes into making Python objects, not into reading JSON.

1. **Layout prediction.** Real JSON repeats a few object layouts: the same keys in the same order. A layout is normally
   learned when it is met for the second time. From then on the parser compares the next 32 bytes with the exact text it
   expects, instead of finding, hashing and looking up each key. With this switched off in the source code, jetjson was
   on average 1.2 instead of 1.4 times as fast as the best of the others in the 11 tests with different documents, and
   0.9 instead of 1.4 times on the 17 files. It then lost 16 of these 28 tests, all to braced, which predicts keys as
   well.
2. **Shared key tables.** Objects with the same keys become dicts that share one key table, the way CPython stores
   instance attributes (PEP 412). Such a dict only stores its values, so it is made faster, and with up to 30 keys the
   dict itself takes a third to two thirds less memory (whole results: often 20 to 45% less, up to 60% for rows of many
   numbers). Objects with optional or shuffled fields share a table with all the keys seen in that place, if there are no
   more than 30 and the objects have a good part of them.
3. **Inline object creation**, with the same steps CPython uses internally, but without the function calls.
4. **SIMD** (AVX2) for strings, whitespace and digits. UTF-8, escapes and lists of integers or of `true`, `false` and
   `null` are decoded in blocks of 32 bytes, almost without branches on the content, so mixtures of alphabets or of
   short and long numbers cost little extra. (Plain ASCII is still several times as fast.) `bytes` and ASCII `str` are
   read in place, except for about one in 64 whose end is too close to the end of a memory page; anything else is copied
   first, which takes temporary memory of up to 1.5 times its length. Long strings with escapes, long lists and large
   objects take some as well; in the worst cases that we could construct it was 12 to 21 times the length of the
   document.
5. **Shared texts.** Where the same few short texts come again and again (a status, a type, the name of a model), only one
   string is made for all of them. That applies to texts of up to 31 ASCII characters.
6. **Knowing when not to.** Objects used as dictionaries, with keys that never repeat, are recognised and parsed without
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

pip install braced orjson ssrjson fastsimdjson jiter msgspec    # the benchmarks compare with those that are installed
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
