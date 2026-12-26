/*
 * jetjson: a JSON parser that builds Python objects directly.
 *
 * What makes it fast:
 *
 *  1. Layout prediction.  Real JSON repeats a handful of object layouts (the same keys in the same
 *     order).  A layout that is met again is learned as a path in a trie of Nodes.  While parsing,
 *     the next key's exact bytes are predicted from the path, so recognising a key is one 32-byte
 *     compare: no scan for the closing quote, no hash, no lookup.
 *  2. Key-sharing dicts.  An object with up to 30 keys that follows a learned path becomes a
 *     split-table dict: CPython's own representation for instance dictionaries (PEP 412).  All dicts
 *     with one layout share a single key table, so creating one only stores its values.
 *  3. Inline object creation.  Strings, numbers, lists and dicts are carved out of pymalloc's pools
 *     and CPython's freelists with the same few instructions CPython uses, without the calls.
 *  4. SIMD for strings, whitespace and digits.  Bytes and ASCII str are read in place, everything
 *     else is copied first.  UTF-8 and escapes are decoded in blocks, almost without branches.
 *
 * Objects that do not follow a learned layout are collected as KeyRefs and values.  Those that lack
 * some fields or have them in another order still share a key table (Union); those whose keys never
 * repeat are parsed without looking for the keys at all (DICTIONARY).
 *
 * Everything here runs with the GIL held and never calls back into Python code while a document is
 * being parsed, so the static state below needs no further locking.  Whatever could run Python code
 * or a garbage collection is done before the parse or after it: see loads().
 */

#define PY_SSIZE_T_CLEAN
#define Py_BUILD_CORE_MODULE 1
#include <Python.h>

#if PY_VERSION_HEX < 0x030E05F0 || PY_VERSION_HEX >= 0x03100000
#  error "jetjson supports CPython 3.14 (from 3.14.5 on, older ones have another garbage collector) and 3.15"
#endif
#if defined(Py_GIL_DISABLED) || defined(Py_DEBUG) || defined(Py_TRACE_REFS)
#  error "jetjson supports regular release builds of CPython only (not free-threaded or debug)"
#endif

#include "pycore_ceval.h"
#include "pycore_dict.h"
#include "pycore_freelist_state.h"
#include "pycore_gc.h"
#include "pycore_interp.h"
#include "pycore_long.h"
#include "pycore_obmalloc.h"
#include "pycore_pyhash.h"
#include "pycore_pymem.h"
#include "pycore_pystate.h"
#include "pycore_runtime.h"

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "_pow5.h"

/* ---------------------------------------------------------------- compiler helpers */

#if defined(_MSC_VER) && !defined(__clang__)
#  include <intrin.h>
#  define LIKELY(x) (x)
#  define UNLIKELY(x) (x)
#  define INLINE static __forceinline
#  define NOINLINE static __declspec(noinline)
INLINE uint32_t ctz32(uint32_t x) { return _tzcnt_u32(x); }
INLINE uint32_t ctz64(uint64_t x) { return (uint32_t)_tzcnt_u64(x); }
INLINE uint32_t clz64(uint64_t x) { return (uint32_t)_lzcnt_u64(x); }
INLINE uint64_t mul128(uint64_t a, uint64_t b, uint64_t *hi) { return _umul128(a, b, hi); }
#else
#  include <cpuid.h>
#  define LIKELY(x) __builtin_expect(!!(x), 1)
#  define UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define INLINE static inline __attribute__((always_inline))
#  define NOINLINE static __attribute__((noinline))
INLINE uint32_t ctz32(uint32_t x) { return (uint32_t)__builtin_ctz(x); }
INLINE uint32_t ctz64(uint64_t x) { return (uint32_t)__builtin_ctzll(x); }
INLINE uint32_t clz64(uint64_t x) { return (uint32_t)__builtin_clzll(x); }
INLINE uint64_t mul128(uint64_t a, uint64_t b, uint64_t *hi)
{
    unsigned __int128 r = (unsigned __int128)a * b;
    *hi = (uint64_t)(r >> 64);
    return (uint64_t)r;
}
#endif

INLINE uint32_t load_u32(const void *p) { uint32_t v; memcpy(&v, p, 4); return v; }
INLINE uint64_t load_u64(const void *p) { uint64_t v; memcpy(&v, p, 8); return v; }

/* ---------------------------------------------------------------- limits */

#define MAX_DEPTH 1024          /* nesting limit, as in orjson */
#define MAX_LEARN_KEYS 64       /* longer objects are treated as dictionaries, not records */
#define NODE_LIMIT 8192         /* learned nodes before the trie is thrown away and relearned ... */
#define NODE_BYTES (2 << 20)    /* ... or total size of their names */
#define TRANS_BITS 14           /* transition table: twice NODE_LIMIT */
#define SEEN_BITS 12
#define MAX_LEARN_LEN 256       /* objects with longer keys are not learned, to bound the memory kept */
#define MAX_PROBES 32           /* in the transition table, in case somebody finds colliding keys */
#define MAX_PATIENCE 32         /* a layout is learned when it is met for the 2nd time, or up to the 32nd: see learn() */
#define KEYS_BITS 9             /* known keys: two for each of 512 slots */
#define KEYS_MAXLEN 256         /* longer keys are not remembered */
#define SIP_MAXLEN 64           /* hash keys up to this length with sip13() */
#define ASIDE_BITS 10
#define UNION_LIMIT 512
#define SMALLSTR_BITS 9
#define KNOWN_BITS 9
#define PAD 64                  /* readable bytes required after (and before) the text */
#define KEEP_BYTES (1 << 20)    /* scratch buffers larger than this are not kept between calls ... */
#define KEEP_IMAGE (4 << 20)    /* ... but images are: getting new memory takes longer than filling it. See image_of() */
#define HUGE_BYTES (16 << 20)   /* forget everything after a document of this size, see trim() */

/* ---------------------------------------------------------------- data structures */

typedef struct Node Node;

/* The keys of objects that share a place in the documents but not a fixed layout (optional fields, or no
   fixed order).  Their dicts share one key table that has all of them. */
typedef struct {
    PyDictKeysObject *dk;       /* NULL: there are too many different keys, stop trying */
    uint32_t restarts;
    int32_t strangers;          /* how sure we are that keys here are not worth remembering: see one_time_key() */
} Union;

/* What to expect of objects in one place: under a certain key, or at the top of the document. */
typedef struct {
    Node *first;                /* first key of the last one that followed a learned layout */
    Union *fields;              /* for the others; NULL if there were none */
    int8_t luck;                /* texts here: how often they turned out to be known, see known_str(), ... */
    uint8_t failures;           /* ... how often in a row that was not worth it, ... */
    uint16_t skip;              /* ... and for how many of the next ones not to look */
} Hint;

/* A key, either as a step in a learned layout or just remembered in KEYS.  The first cache line holds
   everything the hot path needs. */
struct Node {
    uint8_t text[32];           /* the key as written: quote, name, quote, colon and spacing */
    uint32_t mask;              /* which of those bytes must match */
    uint32_t len;               /* bytes to skip when they do.  Over 32: there is more to compare, see
                                   rest_matches().  0: matches nothing */
    Node *next;                 /* successor to expect: the most recently taken one */
    PyDictKeysObject *dk;       /* key table for objects that end here, or NULL */
    Hint child;                 /* objects found under this key.  (.fields is in the second cache line) */
    /* cold */
    PyObject *key;
    Node *parent;
    uint8_t *full;              /* the whole text; == text if it can never outgrow it.  Never moves. */
    uint64_t hash;              /* raw_hash() of the name as written */
    uint32_t name_len;
    uint16_t depth;             /* number of keys up to and including this one */
    uint16_t kind;              /* non-ASCII names from an image, see image_of(): bytes per character.  0 for all others */
    const uint8_t *chars;       /* ... and the real characters */
};
_Static_assert(sizeof(Node) == 128 && offsetof(Node, child.fields) == 64, "the hot half of a Node is one cache line");

#define MAX_GLUE 8              /* longest spacing around a colon that is predicted */
#define IN_IMAGE (1u << 31)     /* added to Node.len if kind != 0, to keep such nodes off the hot path */

/* A key of an object outside the learned layouts. */
typedef struct {
    PyObject *key;              /* a reference if `owned`; else borrowed: nothing it can be is freed during a parse */
    const uint8_t *raw;         /* the name as written, in the document or in a Node */
    const uint8_t *chars;       /* if kind != 0: its real characters, as in a Node */
    uint64_t hash;
    uint32_t len;
    uint16_t kind;
    uint16_t owned;
} KeyRef;

/* An integer with so many digits that CPython checks for signals while it converts them, which can run any
   Python code, or even does it in Python (Lib/_pylong.py).  That has to wait until the document is done. */
typedef struct BigInt {
    struct BigInt *next;
    PyLongObject *op;           /* its stand-in: some int with enough room for the digits */
    char text[];
} BigInt;

typedef struct {
    uint64_t text;              /* up to 7 bytes, zero padded */
    PyObject *str;
} SmallStr;

enum { ROOT, ARRAY, OBJECT };

/* An open container. */
typedef struct {
    size_t base;                /* index of its first value on the value stack */
    Hint *hint;                 /* what to expect of objects here */
    Node *node;                 /* saved position while a nested container is parsed */
    Node *first;                /* first node of this object */
    Hint *key_hint;             /* unlearned objects: the hint of the current key */
    const uint8_t *ws;          /* whitespace expected after a comma ... */
    uint32_t ws_mask;
    uint32_t ws_len;            /* ... and its length; 0 if none */
    uint32_t kind;
    uint32_t strangers;         /* unlearned objects: unknown keys in a row */
} Frame;

typedef struct {
    const uint8_t *start, *end;
    const void *chars;          /* set if the text at `start` is an image of a str, see image_of() */
    int kind;                   /* ... which has this many bytes per character ... */
    int surrogates;             /* ... and unpaired surrogates somewhere */
    int holes;                  /* the image is not complete */
    const char *err;
    const uint8_t *err_at;
    uint8_t glue[MAX_GLUE];     /* what this document writes between a key's closing quote and value */
    uint32_t glue_len;          /* 0 if that is not known, or too long to predict */
    size_t nkeys;               /* used entries of G.keys */
    BigInt *big;                /* to convert at the end */
    PyObject **top;             /* the value stack after int_run() */
} Parser;

static struct {
    poolp *used;                /* pymalloc's table of pools with free blocks (or an empty stand-in) */
    struct _Py_freelists *fl;
    PyGC_Head *anchor;          /* new containers go right behind this one in the young generation */
    PyObject **values;
    PyObject **values_end;
    Py_ssize_t tracked;         /* containers created by the current call */
    int fresh;                  /* ... of which newly allocated, not recycled from a freelist */

    struct _gc_runtime_state *gc;
    PyInterpreterState *interp;
    poolp *pymalloc_used;
    void *(*pymalloc_malloc)(void *, size_t);
    PyDictKeysObject *empty_keys;
    PyObject *literal[4];       /* False, None, True */
    PyObject *decode_error;

    KeyRef *keys;
    size_t keys_cap;
    PyObject **dead;            /* references to drop when the current document is done */
    size_t dead_count, dead_cap;
    uint8_t *pad;
    size_t pad_cap;
    uint8_t *scratch;           /* strings with their escapes undone */
    size_t scratch_cap;
    uint8_t *units;             /* decoded characters */
    size_t units_cap;

    Hint root_hint;
    Hint no_hint;
    uint32_t inline_ws_len;     /* spacing after commas in one-line objects: "a": 1, "b": 2 */
    size_t node_count;
    size_t node_bytes;
    Node *node_block;           /* bump allocator for nodes */
    size_t node_block_left;
    Node *node_blocks[NODE_LIMIT / 64 + 2];
    size_t node_block_count;
    size_t union_count;
    uint32_t patience;          /* sightings of a layout before it is learned */
    uint32_t turn;              /* see starts_dictionary() */
    int flush_pending;
    int no_holes;               /* make complete images only */
    int ready;                  /* set up by module_exec() and not yet given back */
    int sip13_ok;               /* sip13() gives the hashes this interpreter uses */
    uint64_t secret[2];         /* for raw_hash() */
} G;

static Node END_NODE;           /* matches nothing: "no prediction" */
static Node ROOT_NODE;          /* parent of every first key */
static Node GENERIC;            /* stands for "this object left the learned layouts" */
static Node DICTIONARY;         /* the same, and "it is of no use to look for its keys": see one_time_key() */
static Frame FRAMES[MAX_DEPTH + 2];
static SmallStr SMALL[1 << SMALLSTR_BITS];
static _Alignas(32) uint8_t KNOWN_TEXT[1 << KNOWN_BITS][32];     /* zero padded */
static PyObject *KNOWN_STR[1 << KNOWN_BITS];
static Node KEYS[1 << KEYS_BITS][2];        /* keys by raw_hash() */
static uint64_t KEYS_HASH[1 << KEYS_BITS][2];   /* their hashes once more, to rule out most others quickly */
static uint8_t KEYS_LAST[1 << KEYS_BITS];   /* which of the two was used last */
static struct { uint64_t tag; Node *node; } ASIDE[1 << ASIDE_BITS];     /* see aside_tag() */
static Node *TRANS[1 << TRANS_BITS];        /* learned successors */
static uint64_t TRANS_FILTER[128];          /* which of them may exist: a bit each, by hash */
static uint32_t SEEN[1 << SEEN_BITS];       /* fingerprints of key sequences and keys, with a count: see sightings() */
static Union UNIONS[UNION_LIMIT];
static Union MET_ONCE;                      /* marks a place with one unlearned object so far */
static struct pool_header EMPTY_POOL;
static poolp EMPTY_USED[OBMALLOC_USED_POOLS_SIZE];
static struct _Py_freelists EMPTY_FREELISTS;

static const uint8_t KEEP[64] = {   /* KEEP + 32 - n: a mask for the first n of 32 bytes */
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255};
static const uint8_t SPACES[32] = "                               ";
static const uint8_t IOTA[32] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                                 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};

/* ---------------------------------------------------------------- SIMD primitives */

typedef __m256i V;

INLINE V load32(const void *p) { return _mm256_loadu_si256((const __m256i *)p); }
INLINE void store32(void *p, V v) { _mm256_storeu_si256((__m256i *)p, v); }
INLINE __m128i load16(const void *p) { return _mm_loadu_si128((const __m128i *)p); }
INLINE void store16(void *p, __m128i v) { _mm_storeu_si128((__m128i *)p, v); }
INLINE uint32_t eq_mask(V a, V b) { return (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)); }

/* Bits of `mask` at which the 32 bytes at a and b differ. */
INLINE uint32_t differ(const void *a, const void *b, uint32_t mask)
{
    return ~eq_mask(load32(a), load32(b)) & mask;
}

/* Bytes that end a run of plain string text: quote, backslash, controls and non-ASCII.  The signed
   comparison catches the last two ranges at once. */
INLINE uint32_t special_mask(V v)
{
    V quote = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('"'));
    V slash = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('\\'));
    V low = _mm256_cmpgt_epi8(_mm256_set1_epi8(0x20), v);
    return (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(quote, slash), low));
}

/* Bytes that need attention inside a string that is known to be special: quote, backslash, controls. */
INLINE uint32_t stop_mask(V v)
{
    V quote = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('"'));
    V slash = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('\\'));
    V control = _mm256_cmpeq_epi8(_mm256_min_epu8(v, _mm256_set1_epi8(0x1F)), v);
    return (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(quote, slash), control));
}

INLINE uint32_t low_bits(uint32_t n) { return n >= 32 ? 0xFFFFFFFFu : (1u << n) - 1; }

/* memcmp(x, y, n) == 0, inline and good for short texts. */
INLINE int equal_bytes(const void *x, const void *y, size_t n)
{
    const uint8_t *a = x, *b = y;
    if (n >= 32) {
        for (size_t i = 0; i + 32 < n; i += 32) {
            if (differ(a + i, b + i, 0xFFFFFFFFu) != 0) {
                return 0;
            }
        }
        return differ(a + n - 32, b + n - 32, 0xFFFFFFFFu) == 0;
    }
    if (n >= 16) {
        __m128i d = _mm_or_si128(_mm_xor_si128(load16(a), load16(b)), _mm_xor_si128(load16(a + n - 16), load16(b + n - 16)));
        return _mm_testz_si128(d, d);
    }
    if (n >= 8) {
        return ((load_u64(a) ^ load_u64(b)) | (load_u64(a + n - 8) ^ load_u64(b + n - 8))) == 0;
    }
    if (n >= 4) {
        return ((load_u32(a) ^ load_u32(b)) | (load_u32(a + n - 4) ^ load_u32(b + n - 4))) == 0;
    }
    for (size_t i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            return 0;
        }
    }
    return 1;
}

/* First byte at or after p that is not JSON whitespace. */
INLINE const uint8_t *skip_ws(const uint8_t *p)
{
    if (LIKELY(*p > ' ')) {
        return p;
    }
    const V table = _mm256_setr_epi8(' ', 0, 0, 0, 0, 0, 0, 0, 0, '\t', '\n', 0, 0, '\r', 0, 0,
                                     ' ', 0, 0, 0, 0, 0, 0, 0, 0, '\t', '\n', 0, 0, '\r', 0, 0);
    for (;;) {
        V v = load32(p);
        /* The zeros in the table match nothing: only a NUL could equal them, but that looks up entry 0. */
        uint32_t m = ~eq_mask(_mm256_shuffle_epi8(table, v), v);
        if (LIKELY(m)) {
            return p + ctz32(m);
        }
        p += 32;
    }
}

/* ---------------------------------------------------------------- memory */

#define SIZE_CLASS(nbytes) ((uint32_t)(((nbytes) - 1) >> 4))

/* Take a block of (cls + 1) * 16 bytes from pymalloc: pymalloc_alloc() from Objects/obmalloc.c.
   Returns NULL if the slow path is needed (no pool with free blocks, or pymalloc not in use). */
INLINE void *pool_take(uint32_t cls)
{
    poolp pool = G.used[cls + cls];
    if (UNLIKELY(pool == pool->nextpool)) {
        return NULL;
    }
    pymem_block *bp = pool->freeblock;
    pymem_block *next = *(pymem_block **)bp;
    ++pool->ref.count;
    pool->freeblock = next;
    if (UNLIKELY(next == NULL)) {
        if (pool->nextoffset <= pool->maxnextoffset) {
            pool->freeblock = (pymem_block *)pool + pool->nextoffset;
            pool->nextoffset += (cls + 1) << 4;
            *(pymem_block **)(pool->freeblock) = NULL;
        }
        else {  /* the pool is full now: unlink it */
            poolp after = pool->nextpool, before = pool->prevpool;
            after->prevpool = before;
            before->nextpool = after;
        }
    }
    return bp;
}

NOINLINE void *obj_slow(uint32_t cls) { return PyObject_Malloc(((size_t)cls + 1) << 4); }
NOINLINE void *mem_slow(uint32_t cls) { return PyMem_Malloc(((size_t)cls + 1) << 4); }

/* The two differ only in the allocator domain used when pymalloc is replaced or being traced. */
INLINE void *obj_alloc(uint32_t cls)
{
    void *p = pool_take(cls);
    return LIKELY(p != NULL) ? p : obj_slow(cls);
}
INLINE void *mem_alloc(uint32_t cls)
{
    void *p = pool_take(cls);
    return LIKELY(p != NULL) ? p : mem_slow(cls);
}

INLINE void *freelist_pop(struct _Py_freelist *f)
{
    void *op = f->freelist;
    if (op != NULL) {
        f->freelist = *(void **)op;
        f->size--;
    }
    return op;
}

INLINE void init_object(void *op, PyTypeObject *type)
{
    ((PyObject *)op)->ob_refcnt_full = 1;
    ((PyObject *)op)->ob_type = type;
}

/* Enter the young generation, like _PyObject_GC_TRACK(), but behind a fixed object and not at the end.
   Containers are finished inside out, so this lists parents before their children, the order in which a
   collection has the least work.  The counters are settled once per call, in gc_account(). */
INLINE void gc_track(void *op)
{
    PyGC_Head *gc = (PyGC_Head *)op - 1;
    PyGC_Head *anchor = G.anchor;
    PyGC_Head *next = (PyGC_Head *)anchor->_gc_next;
    gc->_gc_next = (uintptr_t)next;
    gc->_gc_prev = (uintptr_t)anchor;
    next->_gc_prev = (uintptr_t)gc;     /* a container of ours or the list head: no flag bits */
    anchor->_gc_next = (uintptr_t)gc;
    G.tracked++;
}

/* ---------------------------------------------------------------- strings */

#define STATE_ASCII ((1u << 2) | (1u << 5) | (1u << 6))         /* kind 1, compact, ascii */
#define STATE_KIND(k) (((uint32_t)(k) << 2) | (1u << 5))        /* compact */

INLINE void ascii_header(PyASCIIObject *op, size_t n)
{
    init_object(op, &PyUnicode_Type);
    op->length = (Py_ssize_t)n;
    op->hash = -1;
    uint64_t state = STATE_ASCII;
    memcpy(&op->state, &state, 8);      /* the four padding bytes too */
}

/* A string shorter than 8 bytes: up to 7 in `text`, zero padded. */
INLINE PyObject *tiny_str(uint64_t text, size_t n)
{
    if (UNLIKELY(n < 2)) {              /* the shared empty and one-character strings */
        return PyUnicode_FromStringAndSize((const char *)&text, (Py_ssize_t)n);
    }
    PyASCIIObject *op = obj_alloc(SIZE_CLASS(sizeof(PyASCIIObject) + 8));
    if (UNLIKELY(op == NULL)) {
        return PyErr_NoMemory();
    }
    ascii_header(op, n);
    memcpy(op + 1, &text, 8);
    return (PyObject *)op;
}

/* ... that is not in the cache: put it there. */
INLINE PyObject *small_str_miss(SmallStr *e, uint64_t text, size_t n)
{
    PyObject *s = tiny_str(text, n);
    if (UNLIKELY(s == NULL)) {
        return NULL;
    }
    PyObject *old = e->str;
    e->text = text;
    e->str = Py_NewRef(s);
    Py_XDECREF(old);
    return s;
}

/* Strings under 8 bytes repeat constantly ("en", "USD", "active"), so they are shared. */
INLINE PyObject *small_str(const uint8_t *s, size_t n)
{
    uint64_t text = _bzhi_u64(load_u64(s), (uint32_t)n * 8);
    SmallStr *e = &SMALL[(text * 0x9E3779B97F4A7C15ull) >> (64 - SMALLSTR_BITS)];
    if (LIKELY(e->text == text)) {
        PyObject *str = e->str;
        Py_INCREF(str);
        return str;
    }
    return small_str_miss(e, text, n);
}

/* 8 <= n < 32 ASCII bytes.  Copies whole blocks: 8 bytes, then the 32 that end the allocation.
   The latter may touch the header (and read up to 8 bytes before s), so the header goes in last. */
INLINE PyObject *short_str(const uint8_t *s, size_t n)
{
    uint32_t cls = (uint32_t)(sizeof(PyASCIIObject) + n) >> 4;
    uint8_t *op = obj_alloc(cls);
    if (UNLIKELY(op == NULL)) {
        return PyErr_NoMemory();
    }
    V tail = load32(s + (size_t)cls * 16 - 56);
    uint64_t head = load_u64(s);
    store32(op + (size_t)cls * 16 - 16, tail);
    memcpy(op + sizeof(PyASCIIObject), &head, 8);
    op[sizeof(PyASCIIObject) + n] = 0;
    ascii_header((PyASCIIObject *)op, n);
    return (PyObject *)op;
}

static int fast_movsb;          /* the CPU claims that "rep movsb" is fast: see cpu_supported() */

/* memcpy() for n > 512 bytes. */
NOINLINE void copy_large(uint8_t *d, const uint8_t *s, size_t n)
{
#ifdef _WIN32
    if (n >= 1 << 20) {     /* blocks of this size come fresh from the system, so write past the cache */
        store32(d, load32(s));
        size_t i = (0 - (uintptr_t)d) & 31;
        for (; i + 64 <= n; i += 64) {
            _mm256_stream_si256((V *)(d + i), load32(s + i));
            _mm256_stream_si256((V *)(d + i + 32), load32(s + i + 32));
        }
        _mm_sfence();
        store32(d + n - 64, load32(s + n - 64));
        store32(d + n - 32, load32(s + n - 32));
        return;
    }
#  ifndef _MSC_VER          /* MinGW's memcpy() is slow */
    if (n < 4096 || !fast_movsb) {
        for (size_t i = 0; i + 32 < n; i += 32) {
            store32(d + i, load32(s + i));
        }
        store32(d + n - 32, load32(s + n - 32));
        return;
    }
    __asm__ volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n) : : "memory");
    return;
#  endif
#endif
    memcpy(d, s, n);
}

/* n >= 32 ASCII bytes. */
NOINLINE PyObject *long_str(const uint8_t *s, size_t n)
{
    size_t bytes = sizeof(PyASCIIObject) + n + 1;
    uint8_t *op = bytes <= SMALL_REQUEST_THRESHOLD ? obj_alloc(SIZE_CLASS(bytes)) : PyObject_Malloc(bytes);
    if (UNLIKELY(op == NULL)) {
        return PyErr_NoMemory();
    }
    uint8_t *d = op + sizeof(PyASCIIObject);
    ascii_header((PyASCIIObject *)op, n);
    if (n <= 512) {
        for (size_t i = 0; i + 32 < n; i += 32) {
            store32(d + i, load32(s + i));
        }
        store32(d + n - 32, load32(s + n - 32));
    }
    else {
        copy_large(d, s, n);
    }
    d[n] = 0;
    return (PyObject *)op;
}

NOINLINE int grow_bytes(uint8_t **buf, size_t *cap, size_t need);
static PyObject *ascii_str(const uint8_t *s, size_t n);

#define ROW(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p)                                       \
    _mm256_setr_epi8((char)(a), (char)(b), (char)(c), (char)(d), (char)(e), (char)(f), (char)(g), \
                     (char)(h), (char)(i), (char)(j), (char)(k), (char)(l), (char)(m), (char)(n), \
                     (char)(o), (char)(p), (char)(a), (char)(b), (char)(c), (char)(d), (char)(e), \
                     (char)(f), (char)(g), (char)(h), (char)(i), (char)(j), (char)(k), (char)(l), \
                     (char)(m), (char)(n), (char)(o), (char)(p))

/* All bits set in the bytes that are a quote or a backslash.  The table tells for the lower half of a byte which of the
   two it could be. */
INLINE V quote_or_slash(V v)
{
    return _mm256_cmpeq_epi8(v, _mm256_shuffle_epi8(ROW(-1, -1, '"', -1, -1, -1, -1, -1, -1, -1, -1, -1, '\\', -1, -1, -1), v));
}

/* v moved up by k < 16 bytes, with the last ones of the block before it coming in. */
#define MOVED_UP(v, before, k) _mm256_alignr_epi8(v, _mm256_permute2x128_si256(before, v, 0x21), 16 - (k))

/* Nonzero where v is not valid UTF-8, given the 32 bytes before it.  This is the lookup algorithm of
   Keiser and Lemire, "Validating UTF-8 In Less Than One Instruction Per Byte" (2021): each bit stands for
   one kind of error, which exists if the three nibble lookups agree on it. */
INLINE V utf8_errors(V v, V before)
{
    enum {
        SHORT = 1, LONG = 2, OVER3 = 4, LARGE = 8, SURROGATE = 16, OVER2 = 32, LARGE8 = 64, OVER4 = 64,
        CONTS = 128, ANY = SHORT | LONG | CONTS, BIG = ANY | LARGE | LARGE8
    };
    const V nibble = _mm256_set1_epi8(0x0F);
    V across = _mm256_permute2x128_si256(before, v, 0x21);
    V prev1 = _mm256_alignr_epi8(v, across, 15);
    V prev2 = _mm256_alignr_epi8(v, across, 14);
    V prev3 = _mm256_alignr_epi8(v, across, 13);
    V high1 = _mm256_shuffle_epi8(
        ROW(LONG, LONG, LONG, LONG, LONG, LONG, LONG, LONG, CONTS, CONTS, CONTS, CONTS,
            SHORT | OVER2, SHORT, SHORT | OVER3 | SURROGATE, SHORT | LARGE | LARGE8 | OVER4),
        _mm256_and_si256(_mm256_srli_epi16(prev1, 4), nibble));
    V low1 = _mm256_shuffle_epi8(
        ROW(ANY | OVER3 | OVER2 | OVER4, ANY | OVER2, ANY, ANY, ANY | LARGE, BIG, BIG, BIG, BIG, BIG, BIG,
            BIG, BIG, BIG | SURROGATE, BIG, BIG),
        _mm256_and_si256(prev1, nibble));
    V high2 = _mm256_shuffle_epi8(
        ROW(SHORT, SHORT, SHORT, SHORT, SHORT, SHORT, SHORT, SHORT, LONG | OVER2 | CONTS | OVER3 | LARGE8 | OVER4,
            LONG | OVER2 | CONTS | OVER3 | LARGE, LONG | OVER2 | CONTS | SURROGATE | LARGE,
            LONG | OVER2 | CONTS | SURROGATE | LARGE, SHORT, SHORT, SHORT, SHORT),
        _mm256_and_si256(_mm256_srli_epi16(v, 4), nibble));
    V special = _mm256_and_si256(_mm256_and_si256(high1, low1), high2);
    /* the third byte of a 3-byte character and the third and fourth of a 4-byte one must follow a
       continuation byte, which the lookups flag as CONTS */
    V third = _mm256_subs_epu8(prev2, _mm256_set1_epi8((char)(0xE0 - 0x80)));
    V fourth = _mm256_subs_epu8(prev3, _mm256_set1_epi8((char)(0xF0 - 0x80)));
    V must = _mm256_and_si256(_mm256_or_si256(third, fourth), _mm256_set1_epi8((char)0x80));
    return _mm256_xor_si256(must, special);
}

/* 16 ASCII characters to 2 or 4 bytes each. */
INLINE void widen_ascii(uint8_t *d, __m128i v, int wide)
{
    if (wide) {
        store32(d, _mm256_cvtepu8_epi32(v));
        store32(d + 32, _mm256_cvtepu8_epi32(_mm_srli_si128(v, 8)));
    }
    else {
        store32(d, _mm256_cvtepu8_epi16(v));
    }
}

/* Shuffles that bring the bytes, or the 2-byte units, whose bits are set in the index to the front. */
static uint8_t PACK1[256][8];
static uint8_t PACK2[256][16];

/* Write those of 8 units of 1, 2 or 4 bytes whose bits are set in `keep`.  Returns the end of what they take, but
   the whole 8, 16 or 32 bytes are written. */
INLINE uint8_t *pack1(uint8_t *d, __m128i v, uint32_t keep)
{
    _mm_storel_epi64((__m128i *)d, _mm_shuffle_epi8(v, _mm_loadl_epi64((const __m128i *)PACK1[keep])));
    return d + (uint32_t)_mm_popcnt_u32(keep);
}

INLINE uint8_t *pack2(uint8_t *d, __m128i v, uint32_t keep)
{
    store16(d, _mm_shuffle_epi8(v, load16(PACK2[keep])));
    return d + 2 * (uint32_t)_mm_popcnt_u32(keep);
}

INLINE uint8_t *pack4(uint8_t *d, V v, uint32_t keep)
{
    store32(d, _mm256_permutevar8x32_epi32(v, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)PACK1[keep]))));
    return d + 4 * (uint32_t)_mm_popcnt_u32(keep);
}

/* The same for all 32 bytes of v. */
INLINE uint8_t *pack_bytes(uint8_t *d, V v, uint32_t keep)
{
    __m128i a = _mm256_castsi256_si128(v), b = _mm256_extracti128_si256(v, 1);
    d = pack1(d, a, keep & 0xFF);
    d = pack1(d, _mm_srli_si128(a, 8), keep >> 8 & 0xFF);
    d = pack1(d, b, keep >> 16 & 0xFF);
    return pack1(d, _mm_srli_si128(b, 8), keep >> 24);
}

/* The same for 32 units whose bytes are in different vectors, the lowest in b0. */
INLINE uint8_t *pack_pairs(uint8_t *d, V b0, V b1, uint32_t keep)
{
    V a = _mm256_unpacklo_epi8(b0, b1), b = _mm256_unpackhi_epi8(b0, b1);
    d = pack2(d, _mm256_castsi256_si128(a), keep & 0xFF);
    d = pack2(d, _mm256_castsi256_si128(b), keep >> 8 & 0xFF);
    d = pack2(d, _mm256_extracti128_si256(a, 1), keep >> 16 & 0xFF);
    return pack2(d, _mm256_extracti128_si256(b, 1), keep >> 24);
}

INLINE uint8_t *pack_wide(uint8_t *d, V b0, V b1, V b2, uint32_t keep)
{
    const V zero = _mm256_setzero_si256();
    V a = _mm256_unpacklo_epi8(b0, b1), b = _mm256_unpackhi_epi8(b0, b1), x = _mm256_unpacklo_epi8(b2, zero), y = _mm256_unpackhi_epi8(b2, zero);
    V q0 = _mm256_unpacklo_epi16(a, x), q1 = _mm256_unpackhi_epi16(a, x);       /* units 0-3 and 16-19, 4-7 and 20-23, */
    V q2 = _mm256_unpacklo_epi16(b, y), q3 = _mm256_unpackhi_epi16(b, y);       /* 8-11 and 24-27, 12-15 and 28-31 */
    d = pack4(d, _mm256_permute2x128_si256(q0, q1, 0x20), keep & 0xFF);
    d = pack4(d, _mm256_permute2x128_si256(q2, q3, 0x20), keep >> 8 & 0xFF);
    d = pack4(d, _mm256_permute2x128_si256(q0, q1, 0x31), keep >> 16 & 0xFF);
    return pack4(d, _mm256_permute2x128_si256(q2, q3, 0x31), keep >> 24);
}

/* Whether 128 bytes are plain text: ASCII without quotes, backslashes and control characters. */
INLINE int plain128(const uint8_t *q)
{
    V a = load32(q), b = load32(q + 32), c = load32(q + 64), d = load32(q + 96);
    V found = _mm256_or_si256(_mm256_or_si256(quote_or_slash(a), quote_or_slash(b)), _mm256_or_si256(quote_or_slash(c), quote_or_slash(d)));
    V least = _mm256_min_epi8(_mm256_min_epi8(a, b), _mm256_min_epi8(c, d));        /* negative if not ASCII */
    return _mm256_movemask_epi8(_mm256_or_si256(found, _mm256_cmpgt_epi8(_mm256_set1_epi8(0x20), least))) == 0;
}

/* Skip plain text, 128 bytes at a time. */
INLINE const uint8_t *skip_plain(const uint8_t *q, const uint8_t *end)
{
    while (end - q >= 128 && plain128(q)) {
        q += 128;
    }
    return q;
}

INLINE int ascii128(const uint8_t *p)
{
    return _mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(load32(p), load32(p + 32)), _mm256_or_si256(load32(p + 64), load32(p + 96)))) == 0;
}

/* Decode n > 0 bytes of valid UTF-8 to units of `width` bytes: 1 if it has nothing beyond U+00FF, 2 if nothing beyond
   U+FFFF, else 4.  For all bytes of a block at once, this computes the character that would end there from the byte
   and the three before it, and then drops the results for those bytes that do not end one.  So there is nothing to
   mispredict, whatever the mix of characters is.  Reads 3 bytes before the text and 32 after it; those next to it must
   be ASCII, like the quotes, but the others can be anything.  Writes up to 128 bytes more than the units, whose number
   it returns.  `plain` tells that there are longer stretches of ASCII, which are worth looking for. */
INLINE size_t utf8_decode(const uint8_t *s, size_t n, uint8_t *out, const int width, int plain)
{
    const V x3f = _mm256_set1_epi8(0x3F), x0f = _mm256_set1_epi8(0x0F), cont = _mm256_set1_epi8(-64);
    uint8_t *d = out;
    const uint8_t *const e = s + n;
    for (const uint8_t *p = s; p < e; p += 32) {
        uint32_t left = e - p < 32 ? (uint32_t)(e - p) : 32;
        V v = load32(p), b1 = load32(p - 1);        /* each byte and the one before it */
        if (plain && _mm256_movemask_epi8(v) == 0) {
            for (; e - p >= 128 && ascii128(p); p += 128) {
                for (int i = 0; i < 128; i += 32) {
                    if (width == 1) {
                        store32(d, load32(p + i));
                    }
                    else {
                        widen_ascii(d, load16(p + i), width == 4);
                        widen_ascii(d + 16 * width, load16(p + i + 16), width == 4);
                    }
                    d += 32 * width;
                }
            }
            /* at least one more block follows: the text ends with something else, or with less than 128 bytes */
            if (p >= e) {
                break;
            }
            v = load32(p);
            b1 = load32(p - 1);
            left = e - p < 32 ? (uint32_t)(e - p) : 32;
        }
        if (width == 1) {
            /* C2 xx is U+00xx, C3 xx is 0x40 more; all but the lead bytes end a character */
            uint32_t ends = _bzhi_u32(~eq_mask(_mm256_max_epu8(v, _mm256_set1_epi8((char)0xC0)), v), left);
            V x = _mm256_and_si256(_mm256_cmpeq_epi8(b1, _mm256_set1_epi8((char)0xC3)), _mm256_set1_epi8(0x40));
            d = pack_bytes(d, _mm256_add_epi8(v, x), ends);
            continue;
        }
        if (_mm256_movemask_epi8(v) == 0) {         /* only ASCII */
            widen_ascii(d, _mm256_castsi256_si128(v), width == 4);
            widen_ascii(d + 16 * width, _mm256_extracti128_si256(v, 1), width == 4);
            d += left * (uint32_t)width;
            continue;
        }
        /* A character ends where no continuation byte follows.  ASCII stands for itself; of the others, the last byte
           has bits 0 to 5, the one before it bits 6 to 11, and so on. */
        uint32_t ends = _bzhi_u32(~(uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(cont, load32(p + 1))), left);
        V ascii = _mm256_cmpgt_epi8(v, _mm256_set1_epi8(-1)), b2 = load32(p - 2);
        V lo = _mm256_or_si256(_mm256_and_si256(v, _mm256_or_si256(ascii, x3f)),
                               _mm256_andnot_si256(ascii, _mm256_and_si256(_mm256_slli_epi16(b1, 6), _mm256_set1_epi8((char)0xC0))));
        V mid = _mm256_and_si256(_mm256_srli_epi16(b1, 2), x0f);        /* bits 8 to 11 */
        V x = _mm256_and_si256(_mm256_slli_epi16(b2, 4), _mm256_set1_epi8((char)0xF0));     /* bits 12 to 15 */
        if (width == 2) {
            V three = _mm256_cmpeq_epi8(_mm256_max_epu8(b2, _mm256_set1_epi8((char)0xE0)), b2);
            mid = _mm256_andnot_si256(ascii, _mm256_or_si256(mid, _mm256_and_si256(x, three)));
            d = pack_pairs(d, lo, mid, ends);
            continue;
        }
        V b3 = load32(p - 3);
        V three = _mm256_andnot_si256(ascii, _mm256_cmpgt_epi8(cont, b1));      /* three bytes or four: b1 is a continuation too */
        V four = _mm256_and_si256(three, _mm256_cmpeq_epi8(_mm256_max_epu8(b3, _mm256_set1_epi8((char)0xF0)), b3));
        mid = _mm256_or_si256(_mm256_andnot_si256(ascii, mid), _mm256_and_si256(x, three));
        V high = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b2, 4), _mm256_set1_epi8(0x03)),
                                 _mm256_and_si256(_mm256_slli_epi16(b3, 2), _mm256_set1_epi8(0x1C)));
        high = _mm256_and_si256(high, four);
        d = pack_wide(d, lo, mid, high, ends);
    }
    return (size_t)(d - out) / (size_t)width;
}

INLINE void wide_header(PyCompactUnicodeObject *u, size_t n, size_t kind)
{
    init_object(u, &PyUnicode_Type);
    u->_base.length = (Py_ssize_t)n;
    u->_base.hash = -1;
    uint64_t state = STATE_KIND(kind);
    memcpy(&u->_base.state, &state, 8);
    u->utf8_length = 0;
    u->utf8 = NULL;
}

/* A new non-ASCII string of n characters that take `kind` bytes each. */
INLINE PyObject *wide_str(const uint8_t *units, size_t n, size_t kind)
{
    size_t text = (n + 1) * kind;
    size_t bytes = (sizeof(PyCompactUnicodeObject) + text + 15) & ~(size_t)15;  /* whole blocks, see below */
    uint8_t *op = bytes <= SMALL_REQUEST_THRESHOLD ? obj_alloc(SIZE_CLASS(bytes)) : PyObject_Malloc(bytes);
    if (UNLIKELY(op == NULL)) {
        return PyErr_NoMemory();
    }
    PyCompactUnicodeObject *u = (PyCompactUnicodeObject *)op;
    wide_header(u, n, kind);
    /* 8 bytes bring the text to a 16-byte boundary; from there on, copy whole blocks */
    uint8_t *d = (uint8_t *)(u + 1);
    memcpy(d, units, 8);
    size_t i = 8;
    if (text > 96) {
        for (; i + 32 <= text; i += 32) {
            store32(d + i, load32(units + i));
        }
    }
    for (; i < text; i += 16) {
        store16(d + i, load16(units + i));
    }
    return (PyObject *)op;
}

/* The string for n > 0 characters in 2-byte units that need `width` bytes each: 1 or 2, or 0 if they are ASCII.  Changes
   the buffer. */
static PyObject *units_str(uint8_t *u, size_t n, int width)
{
    memset(u + n * 2, 0, 2);
    if (width == 2) {
        return wide_str(u, n, 2);
    }
    if (n == 1) {
        return PyUnicode_FromOrdinal(u[0]);     /* a shared one-character string */
    }
    for (size_t i = 0; i <= n; i += 16) {       /* narrow in place */
        store16(u + i, _mm_packus_epi16(load16(u + 2 * i), load16(u + 2 * i + 16)));
    }
    return width == 0 ? ascii_str(u, n) : wide_str(u, n, 1);
}

#define LONG_TEXT 8192          /* larger strings are decoded without a buffer: see utf8_new() */
#define HUGE_TEXT (1 << 18)     /* the same for text with escapes; longer texts are measured first */

INLINE size_t decode_to(uint8_t *out, const uint8_t *s, size_t n, size_t width, int plain)
{
    return width == 1 ? utf8_decode(s, n, out, 1, plain) : width == 2 ? utf8_decode(s, n, out, 2, plain) : utf8_decode(s, n, out, 4, plain);
}

/* utf8_str() for more than LONG_TEXT bytes, known to be valid and to need `width` bytes per character: decode them right
   into the new string.  Whole blocks write up to 8 characters too many, so the end takes a detour. */
NOINLINE PyObject *utf8_long(const uint8_t *s, size_t n, size_t width, int plain)
{
    size_t chars = 0;
    for (size_t i = 0; i < n; i += 32) {        /* all bytes but continuations begin a character */
        for (; plain && n - i >= 128 && ascii128(s + i); i += 128) {
            chars += 128;
        }
        uint32_t begins = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_set1_epi8(-64), load32(s + i)));
        chars += (uint32_t)_mm_popcnt_u32(n - i < 32 ? begins & low_bits((uint32_t)(n - i)) : begins);      /* n - i can be 0 */
    }
    uint8_t rest[4 * 256 + 256];
    PyObject *str = PyUnicode_New((Py_ssize_t)chars, width == 1 ? 0xFF : width == 2 ? 0xFFFF : 0x10FFFF);
    if (str == NULL) {
        return NULL;
    }
    uint8_t *d = PyUnicode_DATA(str);
    size_t first = (n - 224) & ~(size_t)31;
    size_t done = decode_to(d, s, first, width, plain), last = decode_to(rest, s + first, n - first, width, 0);
    memcpy(d + done * width, rest, last * width);
    return str;
}

/* How many bytes per character a string takes.  That depends on its greatest lead byte: from F0 on 4, from C4 on 2. */
INLINE size_t utf8_width(V top)
{
    return eq_mask(_mm256_max_epu8(top, _mm256_set1_epi8((char)0xF0)), top) != 0 ? 4
         : eq_mask(_mm256_max_epu8(top, _mm256_set1_epi8((char)0xC4)), top) != 0 ? 2 : 1;
}

/* The string for n > 0 bytes of valid UTF-8 with at least one non-ASCII byte.  The bytes next to the text must be ASCII,
   and 32 after it must be readable.  `top` has the greatest bytes, and `plain` tells whether there are long stretches of
   ASCII. */
INLINE PyObject *utf8_new(const uint8_t *s, size_t n, V top, int plain)
{
    size_t width = utf8_width(top);
    if (UNLIKELY(n * width > LONG_TEXT)) {
        return utf8_long(s, n, width, plain);
    }
    if (UNLIKELY(G.units_cap < (LONG_TEXT + 40) * 4) && grow_bytes(&G.units, &G.units_cap, (LONG_TEXT + 40) * 4) < 0) {
        return NULL;
    }
    uint8_t *u = G.units;
    size_t chars = decode_to(u, s, n, width, plain);
    if (chars == 1 && width == 1) {
        return PyUnicode_FromOrdinal(u[0]);     /* a shared one-character string */
    }
    memset(u + chars * width, 0, 4);
    return wide_str(u, chars, width);
}

/* The same for text that may not be valid.  Returns NULL without an exception if it is not. */
NOINLINE PyObject *utf8_str(const uint8_t *s, size_t n)
{
    V before = _mm256_setzero_si256(), errors = before, top = before;
    int plain = 0;
    for (size_t i = 0;; i += 32) {
        if ((i & 127) == 0 && _mm256_movemask_epi8(before) == 0) {      /* skip longer stretches of ASCII */
            for (; n - i > 128 && ascii128(s + i); i += 128) {
                plain = 1;
            }
        }
        V v = load32(s + i);
        size_t left = n - i;
        if (left < 32) {
            v = _mm256_and_si256(v, load32(KEEP + 32 - left));
        }
        errors = _mm256_or_si256(errors, utf8_errors(v, before));
        top = _mm256_max_epu8(top, v);
        if (left < 32) {            /* ends with at least one NUL, so a cut-off character is an error */
            break;
        }
        before = v;
    }
    if (UNLIKELY(!_mm256_testz_si256(errors, errors))) {
        return NULL;
    }
    return utf8_new(s, n, top, plain);
}

NOINLINE int grow_bytes(uint8_t **buf, size_t *cap, size_t need)
{
    size_t n = need + need / 2 + 256;
    if (n > KEEP_BYTES) {       /* a reserve must not be the reason for trim() to give the buffer back */
        n = need > KEEP_BYTES ? need : KEEP_BYTES;
    }
    uint8_t *p = PyMem_RawMalloc(n);
    if (p == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    PyMem_RawFree(*buf);
    *buf = p;
    *cap = n;
    return 0;
}

/* Values of hexadecimal digits; negative for everything else. */
static int8_t HEX[256];
/* What a character means after a backslash; 0 if nothing. */
static uint8_t ESCAPE[256];
/* Whether a character can follow the first digits of a number as part of it. */
static uint8_t MORE[256];
/* DOT[n][k] right-aligns the digits of a number with n digits, a point and k digits, 16 bytes in all at most. */
static uint8_t DOT[16][16][16];

static void init_tables(void)
{
    memset(HEX, -1, sizeof(HEX));
    for (int i = 0; i < 10; i++) {
        HEX['0' + i] = (int8_t)i;
    }
    for (int i = 0; i < 6; i++) {
        HEX['a' + i] = HEX['A' + i] = (int8_t)(10 + i);
    }
    for (const char *p = "\"\"\\\\//b\bf\fn\nr\rt\t"; *p; p += 2) {
        ESCAPE[(uint8_t)p[0]] = (uint8_t)p[1];
    }
    for (const char *p = "0123456789.eE"; *p; p++) {
        MORE[(uint8_t)*p] = 1;
    }
    for (int bits = 0; bits < 256; bits++) {
        int k = 0;
        memset(PACK1[bits], 0x80, 8);
        memset(PACK2[bits], 0x80, 16);
        for (int i = 0; i < 8; i++) {
            if (bits >> i & 1) {
                PACK1[bits][k] = (uint8_t)i;
                PACK2[bits][2 * k] = (uint8_t)(2 * i);
                PACK2[bits][2 * k + 1] = (uint8_t)(2 * i + 1);
                k++;
            }
        }
    }
    memset(DOT, 0x80, sizeof(DOT));
    for (int n = 1; n < 16; n++) {
        for (int k = 1; n + 1 + k <= 16; k++) {
            for (int i = 0; i < n + k; i++) {
                DOT[n][k][16 - n - k + i] = (uint8_t)(i < n ? i : i + 1);
            }
        }
    }
}

/* Four hexadecimal digits, or a negative number. */
INLINE int32_t hex4(const uint8_t *p)
{
    return HEX[p[0]] * 4096 | HEX[p[1]] * 256 | HEX[p[2]] * 16 | HEX[p[3]];
}

NOINLINE void *fail(Parser *ps, const uint8_t *at, const char *msg)
{
    ps->err = msg;
    ps->err_at = at;
    return NULL;
}

#define ROTL(x, b) ((x) << (b) | (x) >> (64 - (b)))
#define SIP_ROUND(a, b, c, d)                                                                  \
    do {                                                                                       \
        a += b; c += d; b = ROTL(b, 13) ^ a; d = ROTL(d, 16) ^ c; a = ROTL(a, 32);             \
        c += b; a += d; b = ROTL(b, 17) ^ c; d = ROTL(d, 21) ^ a; c = ROTL(c, 32);             \
    } while (0)

/* The hash of a string's text: SipHash-1-3 with CPython's key.  Reads up to 7 bytes past the end. */
INLINE Py_hash_t sip13(const uint8_t *s, size_t n)
{
    uint64_t k0 = _Py_HashSecret.siphash.k0, k1 = _Py_HashSecret.siphash.k1;
    uint64_t a = k0 ^ 0x736F6D6570736575ull, b = k1 ^ 0x646F72616E646F6Dull;
    uint64_t c = k0 ^ 0x6C7967656E657261ull, d = k1 ^ 0x7465646279746573ull;
    uint64_t last = (uint64_t)n << 56;
    for (; n >= 8; n -= 8, s += 8) {
        uint64_t m = load_u64(s);
        d ^= m;
        SIP_ROUND(a, b, c, d);
        a ^= m;
    }
    last |= _bzhi_u64(load_u64(s), (uint32_t)n * 8);
    d ^= last;
    SIP_ROUND(a, b, c, d);
    a ^= last;
    c ^= 0xFF;
    SIP_ROUND(a, b, c, d);
    SIP_ROUND(a, b, c, d);
    SIP_ROUND(a, b, c, d);
    Py_hash_t h = (Py_hash_t)(a ^ b ^ c ^ d);
    return h == -1 ? -2 : h;
}

/* Any n bytes of ASCII. */
static PyObject *ascii_str(const uint8_t *s, size_t n)
{
    if (n < 8) {
        return tiny_str(_bzhi_u64(load_u64(s), (uint32_t)n * 8), n);
    }
    return n < 32 ? short_str(s, n) : long_str(s, n);
}

/* Which backslashes begin an escape, and which bytes follow one that does?  In a run of backslashes it is every other.
   This finds them without a loop; the method is from simdjson (json_escape_scanner.h).  *carry is 1 if the first byte
   is escaped by the last one of the block before it. */
INLINE void find_escapes(uint32_t slash, uint32_t *carry, uint32_t *begins, uint32_t *escaped)
{
    const uint32_t ODD = 0xAAAAAAAAu;
    uint32_t maybe = slash & ~*carry, codes = ((maybe << 1 | ODD) - maybe) ^ ODD;
    *escaped = codes ^ (slash | *carry);
    *begins = codes & slash;
    *carry = *begins >> 31;
}

/* What the bytes of v stand for after a backslash.  *known tells which of them are one of "\\/bfnrt; the rest is garbage.
   Both tables go by the lower half of (byte >> 1) + (byte >> 5), which is different for these eight. */
INLINE V unescaped(V v, uint32_t *known)
{
    V i = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(v, 1), _mm256_set1_epi8(0x7F)), _mm256_and_si256(_mm256_srli_epi16(v, 5), _mm256_set1_epi8(7)));
    *known = eq_mask(v, _mm256_shuffle_epi8(ROW('\\', -1, '"', -1, 'b', -1, 'f', -1, '/', -1, 'n', -1, 'r', 't', -1, -1), i));
    return _mm256_shuffle_epi8(ROW('\\', 0, '"', 0, '\b', 0, '\f', 0, '/', 0, '\n', 0, '\r', '\t', 0, 0), i);
}

/* A vector that has all bits set in those bytes whose bit is set in the mask. */
INLINE V spread(uint32_t mask)
{
    const V bit = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    V x = _mm256_shuffle_epi8(_mm256_set1_epi32((int)mask), _mm256_setr_epi64x(0, 0x0101010101010101, 0x0202020202020202, 0x0303030303030303));
    return _mm256_cmpeq_epi8(_mm256_and_si256(x, bit), bit);
}

/* A str that is not ASCII is parsed by way of an image with one byte per character: ASCII characters stand for
   themselves and all others become 0xF8 to 0xFF.  So the document's structure can be read as usual, while the
   position of a string in the image is also its position among the original characters, from which it is copied.
   Bytes from 0xF8 do not occur in UTF-8, so the image of a non-ASCII key never matches one from a bytes object.

   The image has no use for the inside of a long string but to find its end.  So where there are many characters in a row
   without a quote, backslash or control character, it can have a hole: a control character, a byte that is not found
   elsewhere in images, and the size of the hole, which is not filled.  image_string() knows about this.  Wherever else the
   parser runs into a hole it fails, and then it tries again with a complete image: see loads(). */
#define HOLE 512                /* a run of such characters must be longer than this to get one */

/* The image of the 32 characters of `kind` bytes at s.  Sets bits in *odd if there are surrogates among them. */
INLINE V image32(const uint8_t *s, const int kind, V *odd)
{
    const V top = _mm256_set1_epi8((char)0xF8), zero = _mm256_setzero_si256();
    if (kind == 1) {
        V v = load32(s);
        return _mm256_or_si256(v, _mm256_and_si256(_mm256_cmpgt_epi8(zero, v), top));
    }
    V a = load32(s), b = load32(s + 32);
    if (kind == 4) {        /* to 2-byte units; anything beyond U+FFFF becomes U+FFFF */
        a = _mm256_packus_epi32(a, b);
        b = _mm256_packus_epi32(load32(s + 64), load32(s + 96));
    }
    const V five = _mm256_set1_epi16((short)0xF800), d8 = _mm256_set1_epi16((short)0xD800), byte = _mm256_set1_epi16(0xFF);
    *odd = _mm256_or_si256(*odd, _mm256_or_si256(_mm256_cmpeq_epi16(_mm256_and_si256(a, five), d8), _mm256_cmpeq_epi16(_mm256_and_si256(b, five), d8)));
    /* the low byte of each character, and the character itself, or 0xFF if that is greater: negative if it is not ASCII */
    V low = _mm256_packus_epi16(_mm256_and_si256(a, byte), _mm256_and_si256(b, byte));
    V most = _mm256_packus_epi16(_mm256_min_epu16(a, byte), _mm256_min_epu16(b, byte));
    V v = _mm256_or_si256(low, _mm256_and_si256(_mm256_cmpgt_epi8(zero, most), top));
    return kind == 2 ? _mm256_permute4x64_epi64(v, 0xD8) : _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

/* The number of characters in front of a quote, a backslash or a control character, or up to 127 less.  Sets bits in
   *odd if there may be surrogates among them. */
INLINE size_t quiet_run(const uint8_t *s, size_t n, const int kind, V *odd)
{
    const V d8 = _mm256_set1_epi16((short)0xD800), byte = _mm256_set1_epi16(0xFF);
    V lowest = _mm256_set1_epi8(-1);    /* of all characters ^ D800: below 800 for surrogates */
    size_t i = 0;
    for (; n - i >= 128; i += 128) {
        V found = _mm256_setzero_si256(), least = _mm256_set1_epi8(-1);
        for (size_t k = i; k < i + 128; k += 32) {
            const uint8_t *p = s + k * (size_t)kind;
            V v = load32(p);
            if (kind != 1) {
                V a = v, b = load32(p + 32);
                if (kind == 4) {
                    a = _mm256_packus_epi32(a, b);
                    b = _mm256_packus_epi32(load32(p + 64), load32(p + 96));
                }
                lowest = _mm256_min_epu16(lowest, _mm256_min_epu16(_mm256_xor_si256(a, d8), _mm256_xor_si256(b, d8)));
                v = _mm256_packus_epi16(_mm256_min_epu16(a, byte), _mm256_min_epu16(b, byte));
            }
            found = _mm256_or_si256(found, quote_or_slash(v));
            least = _mm256_min_epu8(least, v);
        }
        found = _mm256_or_si256(found, _mm256_cmpeq_epi8(_mm256_min_epu8(least, _mm256_set1_epi8(0x1F)), least));
        if (_mm256_movemask_epi8(found) != 0) {
            break;
        }
    }
    *odd = _mm256_or_si256(*odd, _mm256_cmpeq_epi16(_mm256_min_epu16(lowest, _mm256_set1_epi16(0x7FF)), lowest));
    return i;
}

/* Skip text without quotes, backslashes and control characters, 128 bytes at a time. */
INLINE const uint8_t *skip_quiet(const uint8_t *q, const uint8_t *end)
{
    for (; end - q >= 128; q += 128) {
        V a = load32(q), b = load32(q + 32), c = load32(q + 64), d = load32(q + 96);
        V found = _mm256_or_si256(_mm256_or_si256(quote_or_slash(a), quote_or_slash(b)), _mm256_or_si256(quote_or_slash(c), quote_or_slash(d)));
        V least = _mm256_min_epu8(_mm256_min_epu8(a, b), _mm256_min_epu8(c, d));
        if (_mm256_movemask_epi8(_mm256_or_si256(found, _mm256_cmpeq_epi8(_mm256_min_epu8(least, _mm256_set1_epi8(0x1F)), least))) != 0) {
            break;
        }
    }
    return q;
}

/* Whether there is a character that valid JSON has only inside of strings.  The tables have a bit for each group of the
   others: " +,-." and the digits with ":", then "[]", "{}rstu", "aefln" and "E"; both halves of a byte must agree on one. */
INLINE int inside_string(V v)
{
    V low = _mm256_shuffle_epi8(ROW(3, 18, 10, 10, 10, 58, 18, 2, 2, 2, 2, 13, 17, 13, 17, 0), v);
    V high = _mm256_shuffle_epi8(ROW(0, 0, 1, 2, 32, 4, 16, 8, 0, 0, 0, 0, 0, 0, 0, 0), _mm256_and_si256(_mm256_srli_epi16(v, 4), _mm256_set1_epi8(0x0F)));
    return eq_mask(_mm256_and_si256(low, high), _mm256_setzero_si256()) != 0;
}

/* If q is at a hole, its size, else 0. */
INLINE size_t hole_at(const uint8_t *q) { return q[0] == 1 && q[1] == 0x80 ? load_u64(q + 2) : 0; }

INLINE V image_blocks(Parser *ps, uint8_t *out, size_t n, const int kind)
{
    const uint8_t *s = ps->chars;
    V odd = _mm256_setzero_si256();
    size_t i = 0;
    for (size_t step = HOLE; !G.no_holes && n - i >= 2 * HOLE && n - i >= step;) {
        /* If a block is inside a string and nothing ends there, that may be a long one.  (Larger characters are not worth
           a hole if they are ASCII: that can be copied from the image, which is smaller.) */
        V v = image32(s + i * (size_t)kind, kind, &odd);
        if (stop_mask(v) == 0 && (kind == 1 ? inside_string(v) : _mm256_movemask_epi8(v) != 0)) {
            size_t run = quiet_run(s + i * (size_t)kind, n - i, kind, &odd);
            if (run > HOLE) {
                store32(out + i, v);    /* fill this block: an escape that begins before it may reach into it */
                size_t hole = i + 32, size = run - 32;
                out[hole] = 1;
                out[hole + 1] = 0x80;
                memcpy(out + hole + 2, &size, 8);
                ps->holes = 1;
                i += run;
                step = HOLE;
                continue;
            }
        }
        for (size_t e = i + step; i < e; i += 32) {
            store32(out + i, image32(s + i * (size_t)kind, kind, &odd));
        }
        step = step < 8 * HOLE ? 2 * step : step;   /* look less often if there are no long strings */
    }
    for (; i + 32 <= n; i += 32) {
        store32(out + i, image32(s + i * (size_t)kind, kind, &odd));
    }
    if (i < n && n >= 32) {
        store32(out + n - 32, image32(s + (n - 32) * (size_t)kind, kind, &odd));
    }
    else if (i < n) {
        uint8_t block[128] = {0};
        memcpy(block, s, n * (size_t)kind);
        store32(out, image32(block, kind, &odd));
    }
    return odd;
}

/* The image of the n characters at ps->chars. */
NOINLINE const uint8_t *image_of(Parser *ps, size_t n)
{
    if (n + 2 * PAD > G.pad_cap && grow_bytes(&G.pad, &G.pad_cap, n + 2 * PAD) < 0) {
        return NULL;
    }
    uint8_t *out = G.pad + PAD;
    V odd = ps->kind == 1 ? image_blocks(ps, out, n, 1) : ps->kind == 2 ? image_blocks(ps, out, n, 2) : image_blocks(ps, out, n, 4);
    ps->surrogates = !_mm256_testz_si256(odd, odd);
    memset(out + n, 0, PAD);
    return out;
}

/* 16 bytes of text in characters of `want` bytes, made from characters of `kind` bytes. */
INLINE __m128i narrow16(const uint8_t *s, const int kind, const int want)
{
    if (kind == want) {
        return load16(s);
    }
    if (kind == 2) {
        return _mm_packus_epi16(load16(s), load16(s + 16));
    }
    __m128i a = _mm_packus_epi32(load16(s), load16(s + 16));
    return want == 2 ? a : _mm_packus_epi16(a, _mm_packus_epi32(load16(s + 32), load16(s + 48)));
}

/* The same for 32 bytes. */
INLINE V narrow32(const uint8_t *s, const int kind, const int want)
{
    if (kind == want) {
        return load32(s);
    }
    if (kind == 2) {
        return _mm256_permute4x64_epi64(_mm256_packus_epi16(load32(s), load32(s + 32)), 0xD8);
    }
    V a = _mm256_packus_epi32(load32(s), load32(s + 32));
    if (want == 2) {
        return _mm256_permute4x64_epi64(a, 0xD8);
    }
    a = _mm256_packus_epi16(a, _mm256_packus_epi32(load32(s + 64), load32(s + 96)));
    return _mm256_permutevar8x32_epi32(a, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

#define SLACK 128               /* chars_str() reads up to that many bytes too many */

/* Fill the text of a string object at d, `text` bytes, from characters of `kind` bytes.  8 bytes bring d to a 16-byte
   boundary; from there on, copy whole blocks. */
INLINE void copy_chars(uint8_t *d, const uint8_t *s, size_t text, const int kind, const int want)
{
    const size_t ratio = (size_t)(kind / want);
    if (UNLIKELY(kind == want && text > 4096)) {
        copy_large(d, s, text - (size_t)want);
        return;
    }
    _mm_storel_epi64((__m128i *)d, narrow16(s, kind, want));
    size_t i = 8;
    if (text > 96) {
        for (; i + 32 <= text; i += 32) {
            store32(d + i, narrow32(s + i * ratio, kind, want));
        }
    }
    for (; i < text; i += 16) {
        store16(d + i, narrow16(s + i * ratio, kind, want));
    }
}

/* The bytes per character that n > 0 characters of `kind` bytes need: 1, 2 or 4, or 0 if they are ASCII. */
INLINE int width_of(const uint8_t *s, size_t n, const int kind)
{
    const size_t bytes = n * (size_t)kind;
    const V wide = kind == 1 ? _mm256_setzero_si256() : kind == 2 ? _mm256_set1_epi16((short)0xFF00) : _mm256_set1_epi32((int)0xFFFF0000);
    V all = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 128 <= bytes; i += 128) {
        all = _mm256_or_si256(all, _mm256_or_si256(_mm256_or_si256(load32(s + i), load32(s + i + 32)), _mm256_or_si256(load32(s + i + 64), load32(s + i + 96))));
        if (kind != 1 && !_mm256_testz_si256(all, wide)) {
            return kind;        /* no need to look at the rest */
        }
    }
    for (; i + 32 <= bytes; i += 32) {
        all = _mm256_or_si256(all, load32(s + i));
    }
    if (bytes >= 32) {
        all = _mm256_or_si256(all, load32(s + bytes - 32));
    }
    else {
        all = _mm256_and_si256(load32(s), load32(KEEP + 32 - bytes));
    }
    return kind != 1 && !_mm256_testz_si256(all, wide) ? kind
         : kind == 4 && !_mm256_testz_si256(all, _mm256_set1_epi32(0xFF00)) ? 2 : !_mm256_testz_si256(all, _mm256_set1_epi8((char)0x80));
}

/* The same for n >= 32 characters whose image is at `image`: only those blocks matter that are not ASCII there. */
INLINE int width_by_image(const uint8_t *image, const uint8_t *s, size_t n, const int kind)
{
    const V wide = kind == 2 ? _mm256_set1_epi16((short)0xFF00) : _mm256_set1_epi32((int)0xFFFF0000);
    V all = _mm256_setzero_si256();
    for (size_t i = 0; i < n; i += 32) {
        while (n - i >= 128 && ascii128(image + i)) {
            i += 128;
        }
        if (i + 32 > n) {
            i = n - 32;             /* the last 32 characters */
        }
        if (_mm256_movemask_epi8(load32(image + i)) == 0) {
            continue;
        }
        for (size_t k = 0; k < 32 * (size_t)kind; k += 32) {
            all = _mm256_or_si256(all, load32(s + i * (size_t)kind + k));
        }
        if (!_mm256_testz_si256(all, wide)) {
            return kind;
        }
    }
    return kind == 4 && !_mm256_testz_si256(all, _mm256_set1_epi32(0xFF00)) ? 2 : !_mm256_testz_si256(all, _mm256_set1_epi8((char)0x80));
}

/* Copy n >= 32 characters of `kind` bytes to fewer (`want`) bytes each.  Blocks of ASCII come from the image. */
INLINE void copy_by_image(uint8_t *d, const uint8_t *image, const uint8_t *s, size_t n, const int kind, const int want)
{
    for (size_t i = 0; i < n; i += 32) {
        if (i + 32 > n) {
            i = n - 32;
        }
        V v = load32(image + i);
        uint8_t *to = d + i * (size_t)want;
        const uint8_t *from = s + i * (size_t)kind;
        if (_mm256_movemask_epi8(v) != 0) {
            for (int k = 0; k < want; k++) {
                store32(to + 32 * k, narrow32(from + 32 * k * (kind / want), kind, want));
            }
        }
        else if (want == 1) {
            store32(to, v);
        }
        else {
            widen_ascii(to, _mm256_castsi256_si128(v), 0);
            widen_ascii(to + 32, _mm256_extracti128_si256(v, 1), 0);
        }
    }
}

INLINE int has_surrogates(const uint8_t *s, size_t n, int kind)
{
    for (size_t i = 0; i < n * (size_t)kind; i += (size_t)kind) {
        if (((kind == 2 ? (uint32_t)(s[i] | s[i + 1] << 8) : load_u32(s + i)) & 0xFFFFF800) == 0xD800) {
            return 1;
        }
    }
    return 0;
}

/* A new string with a copy of n > 0 characters of `kind` bytes.  If their image is given, they are not all ASCII. */
NOINLINE PyObject *chars_str(Parser *ps, const uint8_t *at, const uint8_t *s, int kind, size_t n, const uint8_t *image)
{
    if (UNLIKELY(ps->surrogates) && kind != 1 && has_surrogates(s, n, kind)) {
        return fail(ps, at, "Unpaired surrogate in string starting at");
    }
    const int need = kind == 1 ? image != NULL || width_of(s, n, 1)
                   : image != NULL && n >= 128 ? (kind == 2 ? width_by_image(image, s, n, 2) : width_by_image(image, s, n, 4))
                   : kind == 2 ? width_of(s, n, 2) : width_of(s, n, 4);
    const int want = need ? need : 1;
    if (UNLIKELY(n == 1) && want == 1) {
        return PyUnicode_FromOrdinal(s[0]);     /* a shared one-character string */
    }
    size_t head = need == 0 ? sizeof(PyASCIIObject) : sizeof(PyCompactUnicodeObject), text = (n + 1) * (size_t)want;
    size_t room = (head + text + 15) & ~(size_t)15;     /* whole blocks */
    uint8_t *op = room <= SMALL_REQUEST_THRESHOLD ? obj_alloc(SIZE_CLASS(room)) : PyObject_Malloc(room);
    if (UNLIKELY(op == NULL)) {
        return PyErr_NoMemory();
    }
    uint8_t *d = op + head;
    switch (image != NULL && n >= 128 && want < kind ? kind * 8 + want + 64 : kind * 8 + want) {
    case 64 + 16 + 1: copy_by_image(d, image, s, n, 2, 1); break;
    case 64 + 32 + 1: copy_by_image(d, image, s, n, 4, 1); break;
    case 64 + 32 + 2: copy_by_image(d, image, s, n, 4, 2); break;
    case 8 + 1: copy_chars(d, s, text, 1, 1); break;
    case 16 + 1: copy_chars(d, s, text, 2, 1); break;
    case 16 + 2: copy_chars(d, s, text, 2, 2); break;
    case 32 + 1: copy_chars(d, s, text, 4, 1); break;
    case 32 + 2: copy_chars(d, s, text, 4, 2); break;
    default: copy_chars(d, s, text, 4, 4);
    }
    memset(d + text - want, 0, (size_t)want);
    if (need == 0) {
        ascii_header((PyASCIIObject *)op, n);
    }
    else {
        wide_header((PyCompactUnicodeObject *)op, n, (size_t)want);
    }
    return (PyObject *)op;
}

/* The original characters of the image at p. */
INLINE const uint8_t *chars_at(const Parser *ps, const uint8_t *p)
{
    return (const uint8_t *)ps->chars + (size_t)(p - ps->start) * (size_t)ps->kind;
}

/* Copy 32 characters of `kind` bytes to `unit` bytes each: the same or 4. */
INLINE void copy32(uint8_t *d, const uint8_t *s, const size_t kind, const size_t unit)
{
    if (kind == unit) {
        for (size_t i = 0; i < 32 * kind; i += 32) {
            store32(d + i, load32(s + i));
        }
        return;
    }
    for (size_t i = 0; i < 32; i += 8) {
        store32(d + 4 * i, kind == 1 ? _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(s + i))) : _mm256_cvtepu16_epi32(load16(s + 2 * i)));
    }
}

/* Find the end of the string at s, which has no other escapes than \n and the like, and count them.  *high gets bits if
   it is not all ASCII.  Returns NULL if there is anything else in the string.  An image can have holes. */
INLINE const uint8_t *measure(const uint8_t *s, const int image, size_t *escapes, uint32_t *high)
{
    uint32_t carry = 0;
    size_t count = 0;
    *high = 0;
    for (const uint8_t *p = s;; p += 32) {
        V v = load32(p);
        uint32_t slash = eq_mask(v, _mm256_set1_epi8('\\')), quote = eq_mask(v, _mm256_set1_epi8('"')), top = (uint32_t)_mm256_movemask_epi8(v);
        uint32_t control = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_set1_epi8(0x20), v)) & ~top;
        uint32_t begins, escaped, known;            /* always: whether there are any is hard to predict */
        find_escapes(slash, &carry, &begins, &escaped);
        unescaped(v, &known);
        uint32_t stop = (quote & ~escaped) | control, text = ~stop & (stop - 1);    /* text: the bytes before the stop */
        if (UNLIKELY((escaped & ~known & (text | (stop & (0 - stop)))) != 0)) {
            return NULL;
        }
        count += (uint32_t)_mm_popcnt_u32(begins & text);
        *high |= top & text;
        if (stop != 0) {
            p += ctz32(stop);
            size_t hole = image ? hole_at(p) : 0;
            if (hole == 0) {
                *escapes = count;
                return *p == '"' ? p : NULL;
            }
            p += hole - 32;
            carry = 0;
        }
    }
}

/* Write those of the 32 characters at c, of `kind` bytes each, whose bits are set in `keep`, as `unit` bytes each.  Those in
   `escaped` are replaced by the bytes in `plain`.  Returns their number, but writes up to 8 more. */
INLINE size_t squeeze(uint8_t *d, const uint8_t *c, V plain, V escaped, uint32_t keep, const size_t kind, const size_t unit)
{
    if (unit == 1) {
        pack_bytes(d, _mm256_blendv_epi8(load32(c), plain, escaped), keep);
    }
    for (int half = 0; unit != 1 && half < 2; half++) {
        __m128i x = half ? _mm256_extracti128_si256(plain, 1) : _mm256_castsi256_si128(plain);
        __m128i m = half ? _mm256_extracti128_si256(escaped, 1) : _mm256_castsi256_si128(escaped);
        if (unit == 2) {
            V v = _mm256_blendv_epi8(load32(c + 32 * half), _mm256_cvtepu8_epi16(x), _mm256_cvtepi8_epi16(m));
            d = pack2(d, _mm256_castsi256_si128(v), keep >> 16 * half & 0xFF);
            d = pack2(d, _mm256_extracti128_si256(v, 1), keep >> (16 * half + 8) & 0xFF);
            continue;
        }
        for (int i = 0; i < 2; i++) {
            const uint8_t *from = c + (size_t)(16 * half + 8 * i) * kind;
            V v = kind == 1 ? _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)from)) : kind == 2 ? _mm256_cvtepu16_epi32(load16(from)) : load32(from);
            d = pack4(d, _mm256_blendv_epi8(v, _mm256_cvtepu8_epi32(x), _mm256_cvtepi8_epi32(m)), keep >> (16 * half + 8 * i) & 0xFF);
            x = _mm_srli_si128(x, 8);
            m = _mm_srli_si128(m, 8);
        }
    }
    return (size_t)_mm_popcnt_u32(keep);
}

/* Copy the next characters of a string, up to 32, from c to d and undo \n and the like among them.  *q is their image.
   *carry is for find_escapes().  Returns 1 if there is something else at the new *q: the closing quote, another escape, a
   hole or a control character. */
INLINE int image_step(const uint8_t **q, const uint8_t *c, uint8_t *d, size_t *used, uint32_t *carry, const size_t kind, const size_t unit)
{
    V v = load32(*q);
    uint32_t slash = eq_mask(v, _mm256_set1_epi8('\\')), stop = stop_mask(v) & ~slash;
    if ((slash | *carry) == 0) {
        copy32(d, c, kind, unit);
        if (stop == 0) {        /* always go on by 32: the next step should not have to wait for this one */
            *q += 32;
            *used += 32;
            return 0;
        }
        uint32_t k = ctz32(stop);
        *q += k;
        *used += k;
        return 1;
    }
    uint32_t begins, escaped, known;
    find_escapes(slash, carry, &begins, &escaped);
    V plain = unescaped(v, &known);
    uint32_t bad = escaped & ~known, text;
    stop = (stop & ~escaped) | bad;
    text = ~stop & (stop - 1);
    *used += squeeze(d, c, plain, spread(escaped), ~begins & text, kind, unit);
    if (stop == 0) {
        *q += 32;
        return 0;
    }
    uint32_t k = ctz32(stop);
    *q = *q + k - (bad >> k & 1);   /* to the backslash, which can be the last byte of the block before */
    *carry = 0;
    return 1;
}

/* image_escaped() for longer strings.  Like string_large(), it measures them first and then writes right into the new
   string.  Returns NULL without an exception or error message if that is not possible. */
INLINE PyObject *image_large(Parser *ps, const uint8_t *s, const uint8_t **pp, const int kind)
{
    size_t escapes, used = 0;
    uint32_t high;
    const uint8_t *e = measure(s, 1, &escapes, &high), *q = s;
    if (e == NULL) {
        return NULL;
    }
    const uint8_t *chars = chars_at(ps, s);
    const size_t unit = (size_t)kind, raw = (size_t)(e - s), n = raw - escapes;
    if (width_of(chars, raw, kind) != kind || (ps->surrogates && has_surrogates(chars, raw, kind))) {
        return NULL;
    }
    PyObject *str = PyUnicode_New((Py_ssize_t)n, kind == 1 ? 0xFF : kind == 2 ? 0xFFFF : 0x10FFFF);
    if (str == NULL) {
        return NULL;
    }
    uint8_t *data = PyUnicode_DATA(str), rest[(64 + 32) * 4];
    size_t direct = n < 64 ? 0 : n - 64;        /* characters from there on take a detour, as whole blocks are written */
    size_t from = 0;                            /* the first one that does */
    int detour = 0;
    uint32_t carry = 0;
    for (;;) {
        if (UNLIKELY(!detour && used > direct)) {
            detour = 1;
            from = used;
        }
        uint8_t *d = detour ? rest + (used - from) * unit : data + used * unit;
        const uint8_t *c = chars_at(ps, q);
        uint8_t block[128];
        size_t room = (size_t)(ps->end - q);
        if (UNLIKELY(room < 32)) {      /* there is nothing to read behind the document */
            c = memcpy(block, c, room * unit);
        }
        if (!image_step(&q, c, d, &used, &carry, unit, unit)) {
            continue;
        }
        size_t hole = hole_at(q);
        if (hole == 0) {
            break;
        }
        for (size_t i = 0; i < hole; i += 32) {
            copy32(data + (used + i) * unit, chars_at(ps, q + i), unit, unit);
        }
        q += hole;
        used += hole;
    }
    if (detour) {
        memcpy(data + from * unit, rest, (n - from) * unit);
    }
    *pp = e + 1;
    return str;
}

NOINLINE PyObject *string_simple(Parser *ps, const uint8_t *s, const uint8_t **pp);

/* image_string() for a string with escapes.  Collects the characters in G.units, `unit` bytes each: as many as they
   have in the document, or 4.  Sets *restart if that turns out to be too few for an escape. */
INLINE PyObject *image_escaped(Parser *ps, const uint8_t *s, const uint8_t **pp, const size_t kind, const size_t unit, int *restart)
{
    const uint8_t *q = s;
    size_t used = 0;
    int measured = 0;
    uint32_t carry = 0;
    for (;;) {
        /* copy everything up to the next stop, in blocks of 32 characters */
        if (UNLIKELY((used + 33) * unit + SLACK > G.units_cap)) {
            if (UNLIKELY(used > HUGE_TEXT / 4 && !measured) && kind == unit) {
                measured = 1;
                PyObject *str = image_large(ps, s, pp, (int)kind);
                if (str != NULL || PyErr_Occurred()) {
                    return str;
                }
            }
            size_t cap = (used + 33) * unit * 2 + 4096;
            uint8_t *p = PyMem_RawRealloc(G.units, cap);
            if (p == NULL) {
                return PyErr_NoMemory();
            }
            G.units = p;
            G.units_cap = cap;
        }
        const uint8_t *chars = chars_at(ps, q);
        uint8_t block[128];
        size_t room = (size_t)(ps->end - q);
        if (UNLIKELY(room < 32)) {      /* there is nothing to read behind the document */
            chars = memcpy(block, chars, room * kind);
        }
        if (!image_step(&q, chars, G.units + used * unit, &used, &carry, kind, unit)) {
            continue;
        }
        if (*q != '\\') {
            size_t hole = hole_at(q);
            if (hole == 0) {
                break;
            }
            if ((used + hole + 33) * unit + SLACK > G.units_cap) {
                size_t cap = (used + hole + 33) * unit * 2 + 4096;
                uint8_t *p = PyMem_RawRealloc(G.units, cap);
                if (p == NULL) {
                    return PyErr_NoMemory();
                }
                G.units = p;
                G.units_cap = cap;
            }
            for (size_t i = 0; i < hole; i += 32) {
                copy32(G.units + (used + i) * unit, chars_at(ps, q + i), kind, unit);
            }
            q += hole;
            used += hole;
            continue;
        }
        if (q[1] != 'u') {
            return q + 1 >= ps->end ? fail(ps, s - 1, "Unterminated string starting at")
                                    : fail(ps, q, "Invalid \\escape");
        }
        int32_t cp = hex4(q + 2);
        if (cp < 0) {
            return fail(ps, q, "Invalid \\uXXXX escape");
        }
        if ((cp & 0xF800) == 0xD800) {
            int32_t low = q[6] == '\\' && q[7] == 'u' ? hex4(q + 8) : -1;
            if (cp >= 0xDC00 || low < 0 || (low & 0xFC00) != 0xDC00) {
                return fail(ps, q, "Unpaired surrogate in \\uXXXX escape");
            }
            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
            q += 6;
        }
        q += 6;
        if (UNLIKELY((uint64_t)(uint32_t)cp >> (8 * unit) != 0)) {
            *restart = 1;
            return NULL;
        }
        memcpy(G.units + used * unit, &cp, unit);
        used++;
    }
    if (*q != '"') {
        return q >= ps->end ? fail(ps, s - 1, "Unterminated string starting at")
                            : fail(ps, q, "Invalid control character at");
    }
    *pp = q + 1;
    return used != 0 ? chars_str(ps, s - 1, G.units, (int)unit, used, NULL) : PyUnicode_New(0, 0);
}

/* string_slow() for an image: s is the start of the string in it. */
NOINLINE PyObject *image_string(Parser *ps, const uint8_t *s, const uint8_t *special, const uint8_t **pp)
{
    const int kind = ps->kind;
    const uint8_t *q = special, *image = *special >= 0x80 ? s : NULL;   /* else a hole has brought us here */
    size_t hole;
    do {
        uint32_t m;
        for (int i = 0; (m = stop_mask(load32(q))) == 0; i++) {
            q += 32;
            if (i == 3) {
                q = skip_quiet(q, ps->end);
            }
        }
        q += ctz32(m);
        hole = hole_at(q);
        q += hole;
        if (hole != 0 && kind != 1) {
            image = NULL;           /* it is not complete */
        }
    } while (hole != 0);
    if (LIKELY(*q == '"')) {
        *pp = q + 1;
        size_t n = (size_t)(q - s), bytes = n * (size_t)kind;
        const uint8_t *chars = chars_at(ps, s), *last = chars + bytes + SLACK - 1, *end = chars_at(ps, ps->end);
        if (UNLIKELY(last > end) && ((uintptr_t)last ^ (uintptr_t)end) >> 12 != 0) {    /* reading that far may hit another page */
            if (bytes + SLACK > G.units_cap && grow_bytes(&G.units, &G.units_cap, bytes + SLACK) < 0) {
                return NULL;
            }
            chars = memcpy(G.units, chars, bytes);
        }
        return chars_str(ps, s - 1, chars, kind, n, image);
    }
    if (kind != 1 && ((uint32_t)_mm256_movemask_epi8(load32(s)) & low_bits(q - s < 32 ? (uint32_t)(q - s) : 32)) == 0) {
        PyObject *str = string_simple(ps, s, pp);
        if (str != NULL || PyErr_Occurred()) {
            return str;
        }
    }
    int restart = 0;
    PyObject *str = kind == 1 ? image_escaped(ps, s, pp, 1, 1, &restart) : kind == 2 ? image_escaped(ps, s, pp, 2, 2, &restart)
                                                                                    : image_escaped(ps, s, pp, 4, 4, &restart);
    return LIKELY(!restart) ? str : kind == 1 ? image_escaped(ps, s, pp, 1, 4, &restart) : image_escaped(ps, s, pp, 2, 4, &restart);
}

/* Make room for more characters at d in G.units, and spread out the 2-byte units that are there to 4 bytes if `widen`.
   Returns the new d, or NULL with an exception. */
NOINLINE uint8_t *units_room(uint8_t *d, int widen)
{
    size_t used = (size_t)(d - G.units) - PAD, cap = (widen ? 4 : 2) * used + 4096;
    if (cap > G.units_cap) {
        uint8_t *p = PyMem_RawRealloc(G.units, cap);
        if (p == NULL) {
            PyErr_NoMemory();
            return NULL;
        }
        G.units = p;
        G.units_cap = cap;
    }
    d = G.units + PAD;
    if (!widen) {
        return d + used;
    }
    for (size_t i = (used + 15) & ~(size_t)15; i != 0; i -= 16) {
        store32(d + 2 * i - 32, _mm256_cvtepu16_epi32(load16(d + i - 16)));
    }
    return d + 2 * used;
}

/* The string at s, in which \\uXXXX escapes stand for characters outside ASCII, as json.dumps() writes it unless told
   otherwise.  It is decoded like UTF-8 in utf8_decode(): for every byte, compute the character that ends there, be it an
   escape or one that stands for itself, and then squeeze out the bytes that do not end one.  The units have 2 bytes, or
   4 from the first surrogate pair on.  Returns NULL without an exception or error message if there is anything in the
   string but ASCII and valid escapes; the caller then takes the general route. */
NOINLINE PyObject *string_units(const uint8_t *s, const uint8_t **pp)
{
    const V zero = _mm256_setzero_si256();
    uint32_t carry = 0;         /* see find_escapes() */
    uint32_t pending = 0;       /* a bit for each byte of the block that is the last digit of an escape begun before it */
    uint32_t paired = 0;        /* ... and of the second half of a surrogate pair whose first half ends before it */
    V nibbles_before = zero, pairs_before = zero, lo_before = zero, hi_before = zero, low = zero, high = zero;
    int wide = 0;
    if (UNLIKELY(G.units_cap < 4096) && grow_bytes(&G.units, &G.units_cap, 4096) < 0) {
        return NULL;
    }
    uint8_t *d = G.units + PAD;     /* PAD: see short_str() */
    for (const uint8_t *p = s;; p += 32) {
        if (UNLIKELY((size_t)(d - G.units) + 256 > G.units_cap) && (d = units_room(d, 0)) == NULL) {
            return NULL;
        }
        V v = load32(p);
        uint32_t slash = eq_mask(v, _mm256_set1_epi8('\\')), quote = eq_mask(v, _mm256_set1_epi8('"'));
        uint32_t other = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_set1_epi8(0x20), v));  /* controls and non-ASCII */
        if ((slash | carry | pending | paired) == 0) {      /* no escapes */
            widen_ascii(d, _mm256_castsi256_si128(v), wide);
            widen_ascii(d + (32 << wide), _mm256_extracti128_si256(v, 1), wide);
            uint32_t stop = quote | other, k = stop != 0 ? ctz32(stop) : 32;
            d += 2 * k << wide;
            if (stop == 0) {
                continue;
            }
            if (p[k] != '"') {
                return NULL;
            }
            *pp = p + k + 1;
            break;
        }

        uint32_t begins, escaped;
        find_escapes(slash, &carry, &begins, &escaped);
        uint32_t stop = quote & ~escaped, text = ~stop & (stop - 1);        /* text: the bytes before the closing quote */
        uint32_t u = escaped & eq_mask(v, _mm256_set1_epi8('u')) & text, simple = escaped & ~u & text;
        uint64_t w = (uint64_t)u << 4 | pending;
        uint32_t last = (uint32_t)w, digits = (uint32_t)(w | w >> 1 | w >> 2 | w >> 3);
        pending = (uint32_t)(w >> 32);

        /* a table for each half of the byte: 1 for 0 to 9, and 2 for a to f and A to F */
        V is_hex = _mm256_and_si256(
            _mm256_shuffle_epi8(ROW(1, 3, 3, 3, 3, 3, 3, 1, 1, 1, 0, 0, 0, 0, 0, 0), v),
            _mm256_shuffle_epi8(ROW(0, 0, 0, 1, 2, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0), _mm256_and_si256(_mm256_srli_epi16(v, 4), _mm256_set1_epi8(0x0F))));
        if (UNLIKELY(((other & text) | (digits & eq_mask(is_hex, zero))) != 0)) {   /* also if the closing quote cuts an escape off */
            return NULL;
        }
        V nibbles = _mm256_add_epi8(_mm256_and_si256(v, _mm256_set1_epi8(0x0F)),
                                    _mm256_and_si256(_mm256_cmpgt_epi8(v, _mm256_set1_epi8(0x3F)), _mm256_set1_epi8(9)));
        V pairs = _mm256_or_si256(_mm256_slli_epi16(MOVED_UP(nibbles, nibbles_before, 1), 4), nibbles);     /* of digits */
        if (simple != 0) {      /* \n and the like */
            uint8_t block[32];
            store32(block, v);
            do {
                uint32_t i = ctz32(simple);
                block[i] = ESCAPE[p[i]];
                if (block[i] == 0) {
                    return NULL;
                }
                simple &= simple - 1;
            } while (simple != 0);
            v = load32(block);
        }
        V hex = spread(last), lo = _mm256_and_si256(pairs, hex), hi = _mm256_and_si256(MOVED_UP(pairs, pairs_before, 2), hex);
        uint32_t ends = (~(begins | u | digits) | last) & text;
        nibbles_before = nibbles;
        pairs_before = pairs;
        low = _mm256_or_si256(low, lo);
        high = _mm256_or_si256(high, hi);
        v = _mm256_or_si256(lo, _mm256_andnot_si256(hex, v));       /* the low bytes of all characters */
        if (!wide && eq_mask(_mm256_and_si256(hi, _mm256_set1_epi8((char)0xF8)), _mm256_set1_epi8((char)0xD8)) != 0) {
            wide = 1;
            if ((d = units_room(d, 1)) == NULL) {
                return NULL;
            }
        }
        if (!wide) {
            d = pack_pairs(d, v, hi, ends);
        }
        else {
            /* The first half of a pair is D800 + a, the second one, 6 bytes later, DC00 + b, and the character is
               10000 + (a << 10) + b. */
            V half = _mm256_and_si256(hi, _mm256_set1_epi8((char)0xFC)), second = _mm256_cmpeq_epi8(half, _mm256_set1_epi8((char)0xDC));
            uint32_t first = eq_mask(half, _mm256_set1_epi8((char)0xD8));
            uint64_t due = (uint64_t)first << 6 | paired;
            paired = (uint32_t)(due >> 32);
            if (UNLIKELY((uint32_t)due != (uint32_t)_mm256_movemask_epi8(second)) || (stop != 0 && paired != 0)) {
                return NULL;
            }
            V a0 = MOVED_UP(lo, lo_before, 6), a1 = MOVED_UP(hi, hi_before, 6);
            lo_before = lo;
            hi_before = hi;
            V b1 = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(a0, 2), _mm256_set1_epi8((char)0xFC)), _mm256_and_si256(hi, _mm256_set1_epi8(3)));
            V b2 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(a1, _mm256_set1_epi8(3)), 2), _mm256_and_si256(_mm256_srli_epi16(a0, 6), _mm256_set1_epi8(3)));
            b2 = _mm256_and_si256(_mm256_add_epi8(b2, _mm256_set1_epi8(1)), second);
            d = pack_wide(d, v, _mm256_blendv_epi8(hi, b1, second), b2, ends & ~first);
        }
        if (stop != 0) {
            *pp = p + ctz32(stop) + 1;
            break;
        }
    }
    uint8_t *units = G.units + PAD;
    size_t n = (size_t)(d - units);
    if (wide) {
        memset(d, 0, 4);
        return wide_str(units, n / 4, 4);
    }
    return units_str(units, n / 2, !_mm256_testz_si256(high, high) ? 2 : _mm256_movemask_epi8(low) != 0);
}

/* Undo the escapes in those of the 32 bytes of v that are in `text`.  They must be known ones.  Writes up to 8 bytes more
   than it returns the end of. */
INLINE uint8_t *undo_escapes(uint8_t *d, V v, uint32_t slash, uint32_t text, uint32_t *carry)
{
    uint32_t begins, escaped, known;
    find_escapes(slash, carry, &begins, &escaped);
    v = _mm256_blendv_epi8(v, unescaped(v, &known), spread(escaped));
    return pack_bytes(d, v, ~begins & text);
}

#define PIECE 8192

/* The string for the UTF-8 text from s to e, in which there are `escapes` escapes like \\n but no others.  Undoes them and
   decodes the text piece by piece, so that only the new string is not in the fast caches.  Returns NULL without an
   exception if the text is not valid. */
static PyObject *text_in_pieces(const uint8_t *s, const uint8_t *e, size_t escapes)
{
    const size_t n = (size_t)(e - s), need = PAD + PIECE + PAD + 4 * (PIECE + PAD) + PAD;
    if (UNLIKELY(G.scratch_cap < need) && grow_bytes(&G.scratch, &G.scratch_cap, need) < 0) {
        return NULL;
    }
    V before = _mm256_setzero_si256(), errors = before, top = before;
    size_t begun = 0, odd = 0;      /* characters, and bytes that are not ASCII */
    for (size_t i = 0;; i += 32) {
        if (_mm256_movemask_epi8(before) == 0) {
            for (; n - i > 128 && ascii128(s + i); i += 128) {
                begun += 128;
            }
        }
        V v = load32(s + i);
        size_t left = n - i;
        if (left < 32) {
            v = _mm256_and_si256(v, load32(KEEP + 32 - left));
        }
        errors = _mm256_or_si256(errors, utf8_errors(v, before));
        top = _mm256_max_epu8(top, v);
        uint32_t begins = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_set1_epi8(-64), v));
        odd += (uint32_t)_mm_popcnt_u32((uint32_t)_mm256_movemask_epi8(v));
        if (left < 32) {            /* ends with at least one NUL, so a cut-off character is an error */
            begun += (uint32_t)_mm_popcnt_u32(begins & low_bits((uint32_t)left));
            break;
        }
        begun += (uint32_t)_mm_popcnt_u32(begins);
        before = v;
    }
    if (UNLIKELY(!_mm256_testz_si256(errors, errors))) {
        return NULL;
    }
    const size_t width = utf8_width(top), chars = begun - escapes;
    const int plain = odd < n / 32;
    const uint32_t dense = escapes > n / 128;       /* then do not guess which blocks have some */
    PyObject *str = PyUnicode_New((Py_ssize_t)chars, width == 1 ? 0xFF : width == 2 ? 0xFFFF : 0x10FFFF);
    if (str == NULL) {
        return NULL;
    }
    uint8_t *out = PyUnicode_DATA(str), *base = G.scratch + PAD, *aside = base + PIECE + PAD;
    base[-1] = '"';                 /* see utf8_decode() */
    size_t kept = 0, done = 0;      /* bytes left over from the piece before, and characters written */
    uint32_t carry = 0;
    while (s < e) {
        uint8_t *d = base + kept;
        const uint8_t *stop = (size_t)(e - s) > PIECE - PAD ? s + (PIECE - PAD) : e;
        for (; s < stop; s += 32) {
            V v = load32(s);
            uint32_t slash = eq_mask(v, _mm256_set1_epi8('\\'));
            if ((slash | carry | dense) == 0 && e - s >= 32) {
                store32(d, v);
                d += 32;
            }
            else {
                d = undo_escapes(d, v, slash, low_bits(e - s < 32 ? (uint32_t)(e - s) : 32), &carry);
            }
        }
        size_t cut = (size_t)(d - base);
        if (s < e) {                /* keep a character that may go on in the next piece */
            do {
                cut--;
            } while (cut != 0 && (int8_t)base[cut] < -64);
        }
        *d = '"';
        uint8_t *to = out + done * width;
        if (LIKELY(chars - done >= cut + 128)) {        /* it writes some more than it should */
            done += decode_to(to, base, cut, width, plain);
        }
        else {
            size_t k = decode_to(aside, base, cut, width, plain);
            memcpy(to, aside, k * width);
            done += k;
        }
        kept = (size_t)(d - base) - cut;        /* at most 4 */
        uint32_t tail = load_u32(base + cut);
        memcpy(base, &tail, 4);
    }
    return str;
}

/* string_simple() for longer strings.  It measures them first, so nothing has to grow, and the text goes right into the
   new string. */
NOINLINE PyObject *string_large(const uint8_t *s, int image, const uint8_t **pp)
{
    size_t escapes;
    uint32_t high, carry = 0;
    const uint8_t *e = measure(s, 0, &escapes, &high);
    if (e == NULL || (image && high != 0)) {
        return NULL;
    }
    PyObject *str;
    if (high != 0) {
        str = text_in_pieces(s, e, escapes);
        *pp = e + 1;
        return str;
    }
    str = PyUnicode_New((Py_ssize_t)((size_t)(e - s) - escapes), 0x7F);
    if (str == NULL) {
        return NULL;
    }
    uint8_t *d = PyUnicode_DATA(str);
    const uint8_t *p = s;
    const uint32_t dense = escapes > (size_t)(e - s) / 128;     /* then do not guess which blocks have some */
    for (; e - p >= 64; p += 32) {      /* what follows takes at least 16 bytes */
        V v = load32(p);
        uint32_t slash = eq_mask(v, _mm256_set1_epi8('\\'));
        if ((slash | carry | dense) == 0) {
            store32(d, v);
            d += 32;
        }
        else {
            d = undo_escapes(d, v, slash, 0xFFFFFFFFu, &carry);
        }
    }
    uint8_t rest[64 + 8], *r = rest;
    for (; p < e; p += 32) {
        V v = load32(p);
        r = undo_escapes(r, v, eq_mask(v, _mm256_set1_epi8('\\')), low_bits((uint32_t)(e - p)), &carry);
    }
    memcpy(d, rest, (size_t)(r - rest));
    *pp = e + 1;
    return str;
}

/* The string at s with escapes like \n, whose text goes to a buffer first.  Again there is no loop over the escapes: see
   string_units().  Returns NULL without an exception or error message if there is something else in the string, such as
   a mistake; the caller then takes the general route. */
NOINLINE PyObject *string_simple(Parser *ps, const uint8_t *s, const uint8_t **pp)
{
    if (UNLIKELY(G.scratch_cap < 4096) && grow_bytes(&G.scratch, &G.scratch_cap, 4096) < 0) {
        return NULL;
    }
    const int image = ps->chars != NULL;        /* it has the text only if that is ASCII */
    uint8_t *base = G.scratch + PAD, *d = base, *limit = G.scratch + G.scratch_cap - 2 * PAD;   /* PAD: see short_str() */
    uint32_t carry = 0, high = 0;
    for (const uint8_t *p = s;; p += 32) {
        if (UNLIKELY(d > limit)) {
            size_t used = (size_t)(d - base), cap = G.scratch_cap * 4;
            if (G.scratch_cap >= HUGE_TEXT) {
                return string_large(s, image, pp);
            }
            uint8_t *q = PyMem_RawRealloc(G.scratch, cap);
            if (q == NULL) {
                return PyErr_NoMemory();
            }
            G.scratch = q;
            G.scratch_cap = cap;
            base = q + PAD;
            d = base + used;
            limit = q + cap - 2 * PAD;
        }
        V v = load32(p);
        uint32_t slash = eq_mask(v, _mm256_set1_epi8('\\')), quote = eq_mask(v, _mm256_set1_epi8('"')), top = (uint32_t)_mm256_movemask_epi8(v);
        uint32_t control = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_set1_epi8(0x20), v)) & ~top;
        if ((slash | carry) == 0) {
            store32(d, v);
            uint32_t stop = quote | control, k = stop != 0 ? ctz32(stop) : 32;
            high |= top & low_bits(k);
            d += k;
            if (UNLIKELY(image && high != 0)) {
                return NULL;
            }
            if (stop == 0) {
                continue;
            }
            if (p[k] != '"') {
                return NULL;
            }
            *pp = p + k + 1;
            break;
        }
        uint32_t begins, escaped, known;
        find_escapes(slash, &carry, &begins, &escaped);
        uint32_t stop = quote & ~escaped, text = ~stop & (stop - 1);        /* text: the bytes before the closing quote */
        V plain = unescaped(v, &known);
        uint32_t bad = (control | (escaped & ~known)) & text;
        high |= top & text;
        if (UNLIKELY(bad != 0 || (image && high != 0))) {
            return high == 0 && p[ctz32(bad)] == 'u' ? string_units(s, pp) : NULL;
        }
        d = pack_bytes(d, _mm256_blendv_epi8(v, plain, spread(escaped)), ~begins & text);
        if (stop != 0) {
            *pp = p + ctz32(stop) + 1;
            break;
        }
    }
    size_t n = (size_t)(d - base);
    if (high == 0) {
        return ascii_str(base, n);
    }
    base[-1] = *d = '"';        /* see utf8_decode() */
    return utf8_str(base, n);
}

/* A string with escapes, the first of them at q.  Undoes them into a UTF-8 buffer first. */
NOINLINE PyObject *string_escaped(Parser *ps, const uint8_t *s, const uint8_t *q, const uint8_t **pp)
{
    size_t head = (size_t)(q - s);
    if (UNLIKELY(head + 512 > G.scratch_cap) && grow_bytes(&G.scratch, &G.scratch_cap, head + 512) < 0) {
        return NULL;
    }
    uint8_t *base = G.scratch + PAD, *d = base + head;      /* PAD: see short_str() */
    uint8_t *limit = G.scratch + G.scratch_cap - PAD;
    memcpy(base, s, head);
    base[-1] = '"';         /* see utf8_decode() */
    uint32_t high = 0;      /* nonzero once there is a non-ASCII byte */
    for (size_t i = 0; i < head; i += 32) {
        V v = load32(s + i);
        size_t left = head - i;
        high |= (uint32_t)_mm256_movemask_epi8(v) & low_bits(left < 32 ? (uint32_t)left : 32);
    }
    for (;;) {
        if (UNLIKELY(d >= limit)) {
            size_t used = (size_t)(d - base), cap = G.scratch_cap * 2;
            uint8_t *p = PyMem_RawRealloc(G.scratch, cap);
            if (p == NULL) {
                return PyErr_NoMemory();
            }
            G.scratch = p;
            G.scratch_cap = cap;
            base = p + PAD;
            d = base + used;
            limit = p + cap - PAD;
        }
        V v = load32(q);
        store32(d, v);
        uint32_t stop = stop_mask(v);
        high |= (uint32_t)_mm256_movemask_epi8(v) & (stop ^ (stop - 1));    /* up to the stop */
        if (stop == 0) {
            q += 32;
            d += 32;
            continue;
        }
        uint32_t k = ctz32(stop);
        q += k;
        d += k;
        if (*q == '\\') {
            uint8_t c = ESCAPE[q[1]];
            if (LIKELY(c != 0)) {
                *d++ = c;
                q += 2;
                continue;
            }
            if (q[1] != 'u') {
                return q + 1 >= ps->end ? fail(ps, s - 1, "Unterminated string starting at")
                                        : fail(ps, q, "Invalid \\escape");
            }
            int32_t cp = hex4(q + 2);
            if (cp < 0) {
                return fail(ps, q, "Invalid \\uXXXX escape");
            }
            if (cp < 0x80) {
                *d++ = (uint8_t)cp;
                q += 6;
                continue;
            }
            if (!high) {
                PyObject *str = string_units(s, pp);
                if (LIKELY(str != NULL) || PyErr_Occurred()) {
                    return str;
                }
            }
            q += 6;
            high = 1;
            if (cp < 0x800) {
                *d++ = (uint8_t)(0xC0 | cp >> 6);
            }
            else {
                if ((cp & 0xF800) == 0xD800) {
                    int32_t low = q[0] == '\\' && q[1] == 'u' ? hex4(q + 2) : -1;
                    if (cp >= 0xDC00 || low < 0 || (low & 0xFC00) != 0xDC00) {
                        return fail(ps, q - 6, "Unpaired surrogate in \\uXXXX escape");
                    }
                    q += 6;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    *d++ = (uint8_t)(0xF0 | cp >> 18);
                    *d++ = (uint8_t)(0x80 | (cp >> 12 & 0x3F));
                }
                else {
                    *d++ = (uint8_t)(0xE0 | cp >> 12);
                }
                *d++ = (uint8_t)(0x80 | (cp >> 6 & 0x3F));
            }
            *d++ = (uint8_t)(0x80 | (cp & 0x3F));
            continue;
        }
        if (LIKELY(*q == '"')) {
            break;
        }
        return q >= ps->end ? fail(ps, s - 1, "Unterminated string starting at")
                            : fail(ps, q, "Invalid control character at");
    }
    *pp = q + 1;
    size_t n = (size_t)(d - base);
    PyObject *str = high ? utf8_str(base, n) : ascii_str(base, n);
    if (UNLIKELY(str == NULL) && !PyErr_Occurred()) {
        return fail(ps, s - 1, "Invalid UTF-8 in string starting at");
    }
    return str;
}

/* A string that needs more than a copy.  s is just after the opening quote; everything before `special`
   is plain.  On success *pp is just after the closing quote. */
NOINLINE PyObject *string_slow(Parser *ps, const uint8_t *s, const uint8_t *special, const uint8_t **pp)
{
    if (UNLIKELY(ps->chars != NULL)) {
        return image_string(ps, s, special, pp);
    }
    /* find the first quote, backslash or control character, and check that what comes before is valid UTF-8 */
    const uint8_t *e = special;
    V before = _mm256_setzero_si256(), errors = before, top = before;
    int plain = special - s >= 128;
    for (int i = 1;; i++) {
        V v = load32(e);
        uint32_t stop = stop_mask(v);
        if (stop != 0) {            /* the end: a NUL behind a cut-off character is an error */
            uint32_t k = ctz32(stop);
            v = _mm256_and_si256(v, load32(KEEP + 32 - k));
            errors = _mm256_or_si256(errors, utf8_errors(v, before));
            top = _mm256_max_epu8(top, v);
            e += k;
            break;
        }
        errors = _mm256_or_si256(errors, utf8_errors(v, before));
        top = _mm256_max_epu8(top, v);
        before = v;
        e += 32;
        if ((i & 3) == 0 && _mm256_movemask_epi8(v) == 0) {     /* now and then see whether a longer stretch of plain text follows */
            for (; ps->end - e >= 128 && plain128(e); e += 128) {
                plain = 1;
            }
        }
    }
    if (LIKELY(*e == '"')) {
        *pp = e + 1;
        if (UNLIKELY(!_mm256_testz_si256(errors, errors))) {
            return fail(ps, s - 1, "Invalid UTF-8 in string starting at");
        }
        return utf8_new(s, (size_t)(e - s), top, plain);
    }
    if (*e == '\\') {
        if (e == special && e[1] == 'u') {
            PyObject *str = string_units(s, pp);
            if (LIKELY(str != NULL) || PyErr_Occurred()) {
                return str;
            }
        }
        else {
            PyObject *str = string_simple(ps, s, pp);
            if (LIKELY(str != NULL) || PyErr_Occurred()) {
                return str;
            }
        }
        return string_escaped(ps, s, e, pp);
    }
    return e >= ps->end ? fail(ps, s - 1, "Unterminated string starting at")
                        : fail(ps, e, "Invalid control character at");
}

NOINLINE PyObject *string_long(Parser *ps, const uint8_t *s, const uint8_t **pp)
{
    const uint8_t *q = s + 32;
    uint32_t m;
    for (int i = 0; (m = special_mask(load32(q))) == 0; i++) {
        q += 32;
        if (i == 3) {
            q = skip_plain(q, ps->end);
        }
    }
    q += ctz32(m);
    if (LIKELY(*q == '"')) {
        *pp = q + 1;
        return long_str(s, (size_t)(q - s));
    }
    return string_slow(ps, s, q, pp);
}

/* A text of 8 to 31 ASCII characters.  In some places the same few come again and again: a status, a type, the name of a
   model.  Then it is faster to look for the string from the last time than to make and free a new one. */
NOINLINE PyObject *known_str(const uint8_t *s, size_t n, Hint *hint)
{
    V text = _mm256_and_si256(load32(s), load32(KEEP + 32 - n));
    size_t i = ((load_u64(s) ^ load_u64(s + n - 8) * 0x9E3779B97F4A7C15ull) * 0xD6E8FEB86659FD93ull) >> (64 - KNOWN_BITS);
    V differs = _mm256_xor_si256(text, load32(KNOWN_TEXT[i]));
    if (LIKELY(_mm256_testz_si256(differs, differs))) {
        if (hint->luck < 12) {
            hint->luck++;
        }
        else {
            hint->failures = 0;
        }
        return Py_NewRef(KNOWN_STR[i]);
    }
    PyObject *str = short_str(s, n);
    if (UNLIKELY(str == NULL)) {
        return NULL;
    }
    PyObject *old = KNOWN_STR[i];
    store32(KNOWN_TEXT[i], text);
    KNOWN_STR[i] = Py_NewRef(str);
    Py_XDECREF(old);
    hint->luck -= 3;                /* so it only goes on where three out of four are known */
    if (hint->luck < -12) {
        hint->luck = -6;
        hint->skip = (uint16_t)(120 << hint->failures);
        hint->failures += hint->failures < 9;
    }
    return str;
}

/* *pp is at the opening quote.  hint is that of the place, or NULL.  (Here and in the like, pp is not passed on to functions that are not inlined: the
   caller's variable could not live in a register then.) */
INLINE PyObject *parse_string(Parser *ps, const uint8_t **pp, Hint *hint)
{
    const uint8_t *s = *pp + 1, *end = s;
    uint32_t m = special_mask(load32(s));
    PyObject *str;
    if (LIKELY(m)) {
        size_t n = ctz32(m);
        if (LIKELY(s[n] == '"')) {
            *pp = s + n + 1;
            if (n < 8) {
                return small_str(s, n);
            }
            if (hint == NULL) {
                return short_str(s, n);
            }
            if (LIKELY(hint->skip != 0)) {
                hint->skip--;
                return short_str(s, n);
            }
            return known_str(s, n, hint);
        }
        str = string_slow(ps, s, s + n, &end);
    }
    else {
        str = string_long(ps, s, &end);
    }
    *pp = end;
    return str;
}

/* ---------------------------------------------------------------- numbers */

INLINE PyObject *small_int(int i) { return (PyObject *)&_PyLong_SMALL_INTS[_PY_NSMALLNEGINTS + i]; }

INLINE PyObject *new_int(uint64_t v, uint32_t neg)
{
    if (v < _PY_NSMALLPOSINTS && (!neg || v <= _PY_NSMALLNEGINTS)) {
        return small_int(neg ? -(int)v : (int)v);
    }
    PyLongObject *op;
    size_t digits;
    if (LIKELY(v <= PyLong_MASK)) {
        digits = 1;
        op = freelist_pop(&G.fl->ints);     /* these have room for one digit only */
        if (op == NULL) {
            op = obj_alloc(SIZE_CLASS(sizeof(PyLongObject)));
        }
        if (UNLIKELY(op == NULL)) {
            return PyErr_NoMemory();
        }
    }
    else {
        digits = v >> (2 * PyLong_SHIFT) ? 3 : 2;
        op = obj_alloc(SIZE_CLASS(offsetof(PyLongObject, long_value.ob_digit) + digits * sizeof(digit)));
        if (UNLIKELY(op == NULL)) {
            return PyErr_NoMemory();
        }
        digit *d = op->long_value.ob_digit;
        d[1] = (digit)((v >> PyLong_SHIFT) & PyLong_MASK);
        if (digits == 3) {
            d[2] = (digit)(v >> (2 * PyLong_SHIFT));
        }
    }
    init_object(op, &PyLong_Type);
    op->long_value.lv_tag = digits << NON_SIZE_BITS | (neg ? SIGN_NEGATIVE : 0);
    op->long_value.ob_digit[0] = (digit)(v & PyLong_MASK);
    return (PyObject *)op;
}

INLINE PyObject *new_float(double x)
{
    PyFloatObject *op = freelist_pop(&G.fl->floats);
    if (op == NULL) {
        op = obj_alloc(SIZE_CLASS(sizeof(PyFloatObject)));
        if (UNLIKELY(op == NULL)) {
            return PyErr_NoMemory();
        }
    }
    init_object(op, &PyFloat_Type);
    op->ob_fval = x;
    return (PyObject *)op;
}

/* w * 10**q, correctly rounded: the Eisel-Lemire algorithm with the fallback-free analysis of Mushtak and
   Lemire.  `plain` promises w != 0 and -27 <= q <= 0, where the result can be neither tiny nor huge. */
INLINE double eisel_lemire(uint64_t w, int64_t q, int plain)
{
    if (!plain && (w == 0 || q < POW5_MIN)) {
        return 0.0;
    }
    if (!plain && q > POW5_MAX) {
        return Py_INFINITY;
    }
    uint32_t lz = clz64(w);
    w <<= lz;
    uint64_t hi, lo = mul128(w, POW5[q - POW5_MIN][0], &hi);
    if (UNLIKELY((hi & 0x1FF) == 0x1FF)) {
        uint64_t hi2;
        mul128(w, POW5[q - POW5_MIN][1], &hi2);
        lo += hi2;
        hi += lo < hi2;
    }
    int upper = (int)(hi >> 63);
    int shift = upper + 64 - 52 - 3;
    uint64_t m = hi >> shift, bits;
    int e2 = (int)(((152170 + 65536) * q) >> 16) + 63 + upper - (int)lz + 1023;
    if (!plain && UNLIKELY(e2 <= 0)) {  /* subnormal or zero */
        if (-e2 + 1 >= 64) {
            return 0.0;
        }
        m >>= -e2 + 1;
        m += m & 1;
        bits = m >> 1;  /* a carry into bit 52 yields the smallest normal number, as it should */
    }
    else {
        /* exactly halfway between two doubles: round to even */
        if (UNLIKELY(lo <= 1) && q >= -4 && q <= 23 && (m & 3) == 1 && (m << shift) == hi) {
            m &= ~1ull;
        }
        m += m & 1;
        m >>= 1;
        /* m has its top bit at 52, or at 53 after a carry.  Adding it to the exponent field accounts for the
           implicit bit, and for the carry by incrementing the exponent. */
        bits = ((uint64_t)(e2 - 1) << 52) + m;
        if (!plain && bits >= 0x7FFull << 52) {
            return Py_INFINITY;
        }
    }
    double x;
    memcpy(&x, &bits, 8);
    return x;
}

NOINLINE double eisel_lemire_any(uint64_t w, int64_t q) { return eisel_lemire(w, q, 0); }

static const double P10D[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
                              1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
static const uint64_t P10U[] = {1ull,
                                10ull,
                                100ull,
                                1000ull,
                                10000ull,
                                100000ull,
                                1000000ull,
                                10000000ull,
                                100000000ull,
                                1000000000ull,
                                10000000000ull,
                                100000000000ull,
                                1000000000000ull,
                                10000000000000ull,
                                100000000000000ull,
                                1000000000000000ull,
                                10000000000000000ull,
                                100000000000000000ull,
                                1000000000000000000ull,
                                10000000000000000000ull};

INLINE double to_double(uint64_t w, int64_t q)
{
    if (w <= 1ull << 53 && q >= -22 && q <= 22) {  /* both operands exact: one correct rounding */
        double x = (double)w;
        return q < 0 ? x / P10D[-q] : x * P10D[q];
    }
    return eisel_lemire_any(w, q);
}

/* Shuffle control that right-aligns the first n of 16 bytes and zeroes the rest: RIGHT + n. */
static const uint8_t RIGHT[33] = {128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
                                  128, 128, 128, 128, 128, 0,   1,   2,   3,   4,   5,
                                  6,   7,   8,   9,   10,  11,  12,  13,  14,  15,  0};

/* The number whose 16 decimal digits are the bytes of t. */
INLINE uint64_t sixteen_digits(__m128i t)
{
    __m128i a = _mm_maddubs_epi16(t, _mm_set1_epi16(1 << 8 | 10));
    __m128i b = _mm_madd_epi16(a, _mm_set1_epi32(1 << 16 | 100));
    __m128i c = _mm_packus_epi32(b, b);
    __m128i d = _mm_madd_epi16(c, _mm_set1_epi32(1 << 16 | 10000));
    uint64_t v = (uint64_t)_mm_cvtsi128_si64(d);
    return (v & 0xFFFFFFFFu) * 100000000ull + (v >> 32);
}

/* The value of the first n <= 16 digits in t (already minus '0'). */
INLINE uint64_t digits_value(__m128i t, uint32_t n)
{
    return sixteen_digits(_mm_shuffle_epi8(t, load16(RIGHT + n)));
}

/* Subtract '0' and tell which bytes are digits. */
INLINE uint32_t digit_mask(const uint8_t *p, __m128i *t)
{
    *t = _mm_sub_epi8(load16(p), _mm_set1_epi8('0'));
    return (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(*t, _mm_set1_epi8(9)), *t));
}

/* Subtract '0' and count the leading digits (at most 16). */
INLINE uint32_t leading_digits(const uint8_t *p, __m128i *t) { return ctz32(~digit_mask(p, t)); }

INLINE int is_digit(uint8_t c) { return (uint8_t)(c - '0') <= 9; }

/* Parse a run of at most 19 digits.  Returns its length, or 20 if it is longer. */
INLINE uint32_t parse_digits(const uint8_t *p, uint64_t *value)
{
    __m128i t;
    uint32_t n = leading_digits(p, &t);
    uint64_t v = digits_value(t, n);
    if (n == 16) {
        uint32_t k = leading_digits(p + 16, &t);
        if (k > 3) {
            return 20;
        }
        v = v * P10U[k] + digits_value(t, k);
        n += k;
    }
    *value = v;
    return n;
}

/* The integer written as text[:n], with its sign: see BigInt. */
static PyObject *later_int(Parser *ps, const uint8_t *text, size_t n)
{
    BigInt *b = PyMem_RawMalloc(sizeof(BigInt) + n + 1);
    size_t room = n / 9 + 1;    /* 9 decimal digits take less than 30 bits */
    PyLongObject *op = b != NULL ? PyObject_Malloc(offsetof(PyLongObject, long_value.ob_digit) + room * sizeof(digit)) : NULL;
    if (op == NULL) {
        PyMem_RawFree(b);
        return PyErr_NoMemory();
    }
    /* It has two digits, because CPython recycles ints with one or none, whatever the size of their blocks.  A stand-in
       that is dropped without having got its value must not end up as the memory of some small int. */
    init_object(op, &PyLong_Type);
    op->long_value.lv_tag = (uintptr_t)2 << NON_SIZE_BITS;
    op->long_value.ob_digit[0] = 0;
    op->long_value.ob_digit[1] = 1;
    memcpy(b->text, text, n);
    b->text[n] = 0;
    b->op = (PyLongObject *)Py_NewRef(op);      /* the document may drop the value again: a repeated key */
    b->next = ps->big;
    ps->big = b;
    return (PyObject *)op;
}

/* Give the stand-ins their values.  Consumes the reference to the parsed document `res`, which may be NULL, and
   returns it, or NULL with an exception (such as for exceeding sys.set_int_max_str_digits()). */
static PyObject *convert_later_ints(Parser *ps, PyObject *res)
{
    for (BigInt *b = ps->big, *next; b != NULL; b = next) {
        next = b->next;
        PyLongObject *v = res != NULL ? (PyLongObject *)PyLong_FromString(b->text, NULL, 10) : NULL;
        if (v != NULL) {
            memcpy(b->op->long_value.ob_digit, v->long_value.ob_digit, (v->long_value.lv_tag >> NON_SIZE_BITS) * sizeof(digit));
            b->op->long_value.lv_tag = v->long_value.lv_tag;
            Py_DECREF(v);
        }
        else {
            Py_CLEAR(res);
        }
        Py_DECREF(b->op);
        PyMem_RawFree(b);
    }
    return res;
}

/* Any number at all: checks the grammar and converts it.  Very long numbers and all errors end here. */
NOINLINE PyObject *number_slow(Parser *ps, const uint8_t *p, const uint8_t **pp)
{
    uint32_t neg = *p == '-';
    const uint8_t *first = p + neg, *q = first;
    if (!is_digit(*q)) {
        return fail(ps, p, "Expecting value");
    }
    if (*q == '0' && is_digit(q[1])) {
        return fail(ps, p, "Leading zeros are not allowed in numbers");
    }
    uint64_t w = 0;
    int64_t e10 = 0;
    int digits = 0;             /* significant digits collected in w, at most 19 */
    int inexact = 0, is_float = 0;
    for (; is_digit(*q); q++) {
        if (digits < 19) {
            w = w * 10 + (*q - '0');
            digits += w != 0;
        }
        else {
            e10++;
            inexact |= *q != '0';
        }
    }
    size_t int_digits = (size_t)(q - first);
    if (*q == '.') {
        is_float = 1;
        q++;
        if (!is_digit(*q)) {
            return fail(ps, q, "Expecting a digit after the decimal point");
        }
        for (; is_digit(*q); q++) {
            if (digits < 19) {
                w = w * 10 + (*q - '0');
                digits += w != 0;
                e10--;
            }
            else {
                inexact |= *q != '0';
            }
        }
    }
    if ((*q | 0x20) == 'e') {
        is_float = 1;
        q++;
        int eneg = *q == '-';
        q += eneg || *q == '+';
        if (!is_digit(*q)) {
            return fail(ps, q, "Expecting a digit in the exponent");
        }
        int64_t x = 0;
        for (; is_digit(*q); q++) {
            if (x < 1000000000000) {
                x = x * 10 + (*q - '0');
            }
        }
        e10 += eneg ? -x : x;
    }
    *pp = q;
    if (!is_float && int_digits <= 19) {
        return new_int(w, neg);
    }
    if (is_float) {
        double x = to_double(w, e10);
        if (!inexact || x == eisel_lemire_any(w + 1, e10)) {
            return new_float(neg ? -x : x);
        }
    }
    if (!is_float && int_digits <= 200) {
        /* Collect 9 decimal digits at a time into digits of 30 bits. */
        digit big[24];
        size_t size = 0, left = int_digits;
        for (const uint8_t *s = first; left != 0;) {
            size_t k = left % 9 ? left % 9 : 9;
            uint64_t carry = 0;
            for (size_t i = 0; i < k; i++) {
                carry = carry * 10 + (*s++ - '0');
            }
            uint64_t scale = P10U[k];
            for (size_t i = 0; i < size; i++) {
                carry += big[i] * scale;
                big[i] = (digit)(carry & PyLong_MASK);
                carry >>= PyLong_SHIFT;
            }
            if (carry != 0) {
                big[size++] = (digit)carry;
            }
            left -= k;
        }
        size_t bytes = offsetof(PyLongObject, long_value.ob_digit) + size * sizeof(digit);
        PyLongObject *op = obj_alloc(SIZE_CLASS(bytes));
        if (op == NULL) {
            return PyErr_NoMemory();
        }
        init_object(op, &PyLong_Type);
        op->long_value.lv_tag = size << NON_SIZE_BITS | (neg ? SIGN_NEGATIVE : 0);
        memcpy(op->long_value.ob_digit, big, size * sizeof(digit));
        return (PyObject *)op;
    }
    /* A very big integer, or digits past the 19th decide the rounding: let CPython convert it. */
    size_t n = (size_t)(q - p);
    if (!is_float && int_digits > 5000) {
        return later_int(ps, p, n);
    }
    char *copy = PyMem_Malloc(n + 1);
    if (copy == NULL) {
        return PyErr_NoMemory();
    }
    memcpy(copy, p, n);
    copy[n] = 0;
    PyObject *res;
    if (is_float) {
        double x = PyOS_string_to_double(copy, NULL, NULL);
        res = x == -1.0 && PyErr_Occurred() ? NULL : new_float(x);
    }
    else {
        res = PyLong_FromString(copy, NULL, 10);
    }
    PyMem_Free(copy);
    return res;
}

/* The number at p has n digits before the point, with the value `whole`, and k (at most 16) known digits after it,
   with the value `fraction`: do the rest.  Without a point k is 0.  Gives up on more than 19 digits. */
NOINLINE PyObject *number_rest(Parser *ps, const uint8_t *p, const uint8_t **pp, uint32_t n, uint64_t whole,
                               uint32_t k, uint64_t fraction)
{
    uint32_t neg = *p == '-';
    const uint8_t *q = p + neg + n;
    uint64_t w = whole;
    int64_t e10 = 0;
    if (*q == '.') {
        q++;
        if (k == 16) {
            __m128i t;
            uint32_t more = leading_digits(q + 16, &t);
            if (UNLIKELY(more > 3)) {
                return number_slow(ps, p, pp);
            }
            fraction = fraction * P10U[more] + digits_value(t, more);
            k += more;
        }
        if (UNLIKELY(k == 0 || (whole != 0 && n + k > 19))) {
            return number_slow(ps, p, pp);
        }
        w = whole * P10U[k] + fraction;
        e10 = -(int64_t)k;
        q += k;
    }
    if ((*q | 0x20) == 'e') {
        uint8_t sign = q[1];
        q += 1 + (sign == '-' || sign == '+');
        /* up to three digits, without a branch for each */
        uint32_t t = load_u32(q) ^ 0x30303030;
        uint32_t other = ((t + 0x76767676) | t) & 0x80808080;       /* bytes that are not digits */
        if (UNLIKELY((other & 0xFF) != 0 || other == 0)) {
            return number_slow(ps, p, pp);
        }
        uint32_t bits = ctz32(other) - 7;       /* 8, 16 or 24 */
        t <<= 32 - bits;
        int32_t x = (int32_t)((t >> 24) + (t >> 16 & 0xFF) * 10 + (t >> 8 & 0xFF) * 100);
        q += bits / 8;
        e10 += sign == '-' ? -x : x;
    }
    *pp = q;
    double x = to_double(w, e10);
    return new_float(neg ? -x : x);
}

/* Integers of 16 to 19 digits, perhaps with a fraction or exponent. */
NOINLINE PyObject *number_long(Parser *ps, const uint8_t *p, const uint8_t **pp)
{
    uint32_t neg = *p == '-';
    const uint8_t *d = p + neg;
    uint64_t w;
    uint32_t n = parse_digits(d, &w);
    if (UNLIKELY(n - 1 >= 19 || (n > 1 && *d == '0'))) {
        return number_slow(ps, p, pp);
    }
    if (LIKELY(d[n] != '.' && (d[n] | 0x20) != 'e')) {
        *pp = d + n;
        return new_int(w, neg);
    }
    uint32_t k = 0;
    uint64_t f = 0;
    if (d[n] == '.') {
        __m128i t;
        k = leading_digits(d + n + 1, &t);
        f = digits_value(t, k);
    }
    return number_rest(ps, p, pp, n, w, k, f);
}

/* *pp is at '-' or a digit.  Counts the integers in *ints, if that is not NULL. */
INLINE PyObject *parse_number(Parser *ps, const uint8_t **pp, uint32_t *const ints)
{
    const uint8_t *p = *pp, *stop = p;
    uint32_t neg = *p == '-';
    const uint8_t *d = p + neg;
    PyObject *obj;
    /* Integers of up to three digits.  Branches do better here than arithmetic: they tend to be predictable, and
       then the parser can go on without waiting for the length. */
    uint32_t v = (uint32_t)d[0] - '0', x1 = (uint32_t)d[1] - '0', x2 = (uint32_t)d[2] - '0';
    if (x1 > 9) {
        if (!MORE[d[1]] && v <= 9) {
            if (ints != NULL) ++*ints;
            *pp = d + 1;
            return new_int(v, neg);
        }
    }
    else if (x2 > 9) {
        if (!MORE[d[2]] && v - 1 < 9) {
            if (ints != NULL) ++*ints;
            *pp = d + 2;
            return new_int(v * 10 + x1, neg);
        }
    }
    else if (!MORE[d[3]] && v - 1 < 9) {
        if (ints != NULL) ++*ints;
        *pp = d + 3;
        return new_int(v * 100 + x1 * 10 + x2, neg);
    }
    __m128i t;
    uint32_t mask = digit_mask(d, &t), n = ctz32(~mask);
    uint8_t c = d[n];
    /* 1 to 15 digits, no leading zero */
    if (LIKELY(n - 1 < 15 && (n == 1 || *d != '0'))) {
        if (c == '.') {
            uint32_t k = ctz32(~(mask >> (n + 1)));
            if (n + 1 + k < 16) {   /* the whole number is in t */
                uint8_t end = d[n + 1 + k];
                if (LIKELY(k != 0 && (end | 0x20) != 'e')) {
                    uint64_t w = sixteen_digits(_mm_shuffle_epi8(t, load16(DOT[n][k])));
                    double x = (double)w / P10D[k];     /* both exact: one correct rounding */
                    *pp = d + n + 1 + k;
                    return new_float(neg ? -x : x);
                }
                uint64_t w = k != 0 ? sixteen_digits(_mm_shuffle_epi8(t, load16(DOT[n][k]))) : 0;
                obj = number_rest(ps, p, &stop, n, digits_value(t, n), k, w % P10U[k]);
                *pp = stop;
                return obj;
            }
            const uint8_t *f = d + n + 1;
            __m128i t2;
            k = leading_digits(f, &t2);
            uint64_t whole = digits_value(t, n), part = digits_value(t2, k);
            uint32_t known = k;
            if (k == 16) {      /* numbers below 1 often have more */
                __m128i t3;
                uint32_t more = leading_digits(f + 16, &t3);
                if (more <= 3) {
                    part = part * P10U[more] + digits_value(t3, more);
                    k += more;
                }
            }
            uint8_t end = f[k];
            if (LIKELY(k - 1 < 19 && (n + k <= 19 || whole == 0) && (end | 0x20) != 'e' && !is_digit(end))) {
                uint64_t w = whole * P10U[k] + part;
                /* With at most 15 digits, w and the power are exact and one division rounds correctly.  Some
                   longer ones would be exact too, but testing for that costs more in mispredictions. */
                double x = n + k <= 15 || UNLIKELY(w == 0) ? (double)w / P10D[k]
                                                           : eisel_lemire(w, -(int64_t)k, 1);
                *pp = f + k;
                return new_float(neg ? -x : x);
            }
            obj = number_rest(ps, p, &stop, n, whole, known, digits_value(t2, known));
            *pp = stop;
            return obj;
        }
        if (LIKELY((c | 0x20) != 'e')) {
            if (ints != NULL) ++*ints;
            *pp = d + n;
            return new_int(digits_value(t, n), neg);
        }
        obj = number_rest(ps, p, &stop, n, digits_value(t, n), 0, 0);
    }
    else {
        obj = number_long(ps, p, &stop);
    }
    *pp = stop;
    return obj;
}

/* Whether an integer of up to 7 digits and a comma follow. */
INLINE int short_integer(const uint8_t *p)
{
    p += *p == '-';
    uint64_t x = load_u64(p) ^ 0x3030303030303030ull;       /* digits become 0 to 9 */
    uint64_t other = ((x + 0x7676767676767676ull) | x) & 0x8080808080808080ull;
    return other != 0 && p[ctz64(other) >> 3] == ',';
}

/* Pixels, token ids, quantised vectors: numbers so short that guessing their length wrong costs the CPU more than all
   the rest.  So this looks for all the separators in a block of 32 bytes at once, and computes the numbers before them
   without any branch on their length.

   Appends integers of up to 8 digits to the value stack at vp, as long as three or more of them end within the block at p,
   and then those that follow.  They are separated by a comma and `gap` spaces, 0 or 1.  Returns where the comma or bracket
   after the last one is, p if there was nothing for it, or NULL if out of memory.  ps->top is the new top of the stack. */
NOINLINE const uint8_t *int_run(Parser *ps, const uint8_t *p, PyObject **vp, uint32_t gap)
{
    const uint8_t *at = p;
    const V zero = _mm256_setzero_si256();
    uint32_t least = 3;
    while (G.values_end - vp > 16) {
        V v = load32(p), t = _mm256_sub_epi8(v, _mm256_set1_epi8('0')), is_digit = _mm256_cmpeq_epi8(_mm256_min_epu8(t, _mm256_set1_epi8(9)), t);
        uint32_t digits = (uint32_t)_mm256_movemask_epi8(is_digit), commas = eq_mask(v, _mm256_set1_epi8(',')), first = digits & ~(digits << 1);
        uint32_t spaces = eq_mask(v, _mm256_set1_epi8(' ')) & commas << 1 & (0 - gap);
        uint32_t signs = eq_mask(v, _mm256_set1_epi8('-')) & first >> 1 & ((gap ? spaces : commas) << 1 | 1);
        uint32_t other = ~(digits | commas | spaces | signs);
        uint32_t ends = (commas | eq_mask(v, _mm256_set1_epi8(']'))) & (other ^ (other - 1));      /* up to the first other byte */
        uint32_t n = (uint32_t)_mm_popcnt_u32(ends);
        if (n < least) {
            break;
        }
        uint32_t last = 63 - clz64(ends), all = (2u << last) - 1;       /* what the numbers take */
        uint32_t two = digits & digits >> 1, four = two & two >> 2, five = four & digits >> 4, nine = four & four >> 4 & digits >> 8;
        /* missing digits, leading zeros, and too many digits: the general route knows what to do */
        uint32_t bad = (ends & ~(digits << 1)) | (eq_mask(t, zero) & two & first) | nine;
        if (UNLIKELY((bad & all) != 0)) {
            break;
        }
        V d = _mm256_and_si256(t, is_digit);
        if (LIKELY(((five | signs) & all) == 0)) {
            /* For every byte, the number that ends before it: the last digit, and the ones before it as far as there are
               only digits in between.  Then keep those before a separator. */
            V has2 = MOVED_UP(is_digit, zero, 2), has3 = _mm256_and_si256(has2, MOVED_UP(is_digit, zero, 3));
            V d1 = MOVED_UP(d, zero, 1), d2 = MOVED_UP(d, zero, 2), d3 = _mm256_and_si256(has2, MOVED_UP(d, zero, 3)), d4 = _mm256_and_si256(has3, MOVED_UP(d, zero, 4));
            const V by10 = _mm256_set1_epi16(10 << 8 | 1), by100 = _mm256_set1_epi16(100);
            V lo = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpacklo_epi8(d1, d2), by10), _mm256_mullo_epi16(_mm256_maddubs_epi16(_mm256_unpacklo_epi8(d3, d4), by10), by100));
            V hi = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpackhi_epi8(d1, d2), by10), _mm256_mullo_epi16(_mm256_maddubs_epi16(_mm256_unpackhi_epi8(d3, d4), by10), by100));
            uint16_t values[16 + 8];
            uint8_t *to = pack2((uint8_t *)values, _mm256_castsi256_si128(lo), ends & 0xFF);
            to = pack2(to, _mm256_castsi256_si128(hi), ends >> 8 & 0xFF);
            to = pack2(to, _mm256_extracti128_si256(lo, 1), ends >> 16 & 0xFF);
            pack2(to, _mm256_extracti128_si256(hi, 1), ends >> 24);
            V small = _mm256_cmpgt_epi16(_mm256_set1_epi16(_PY_NSMALLPOSINTS), load32(values));
            if (LIKELY((~(uint32_t)_mm256_movemask_epi8(small) & low_bits(2 * n)) == 0)) {
                for (int i = 0; i < 16; i += 4) {       /* the shared small ints are in one array */
                    V index = _mm256_cvtepu16_epi64(_mm_loadl_epi64((const __m128i *)(values + i)));
                    store32(vp + i, _mm256_add_epi64(_mm256_set1_epi64x((long long)(uintptr_t)small_int(0)), _mm256_slli_epi64(index, 5)));
                }
                vp += n;
            }
            else {
                for (uint32_t i = 0; i < n; i++) {
                    if (UNLIKELY((*vp = new_int(values[i], 0)) == NULL)) {
                        goto no_memory;
                    }
                    vp++;
                }
            }
        }
        else {
            uint8_t text[8 + 32];       /* the digits, as numbers */
            _mm_storel_epi64((__m128i *)text, _mm_setzero_si128());
            store32(text + 8, d);
            for (; ends != 0; ends &= ends - 1, first &= first - 1) {
                uint32_t from = ctz32(first), to = ctz32(ends), drop = 64 - 8 * (to - from);
                uint64_t x = load_u64(text + to) >> drop << drop;       /* 8 digits, the first of them 0 */
                x = x * 10 + (x >> 8);
                x = ((x & 0x000000FF000000FFull) * 0x000F424000000064ull + (x >> 16 & 0x000000FF000000FFull) * 0x0000271000000001ull) >> 32;
                if (UNLIKELY((*vp = new_int((uint32_t)x, signs << 1 >> from & 1)) == NULL)) {
                    goto no_memory;
                }
                vp++;
            }
        }
        at = p += last;
        if (*p != ',' || (gap && p[1] != ' ')) {
            break;
        }
        p += 1 + gap;
        least = 1;
    }
    ps->top = vp;
    return at;
no_memory:
    ps->top = vp;
    return NULL;
}

_Static_assert(sizeof(PyLongObject) == 32, "see small_int() in int_run()");

/* The same for true, false and null.  Here the blocks simply follow each other, so none has to wait for the one before;
   what reaches from one into the next is carried over. */
NOINLINE const uint8_t *literal_run(Parser *ps, const uint8_t *p, PyObject **vp, uint32_t gap)
{
    const uint8_t *at = p;
    const V none = _mm256_set1_epi64x((long long)(uintptr_t)Py_None), yes = _mm256_set1_epi64x((long long)(uintptr_t)Py_True), no = _mm256_set1_epi64x((long long)(uintptr_t)Py_False);
    uint64_t trues = 0, nulls = 0, falses = 0, starts = 1, blanks = 0;  /* where they have to end or begin; the lower half is for this block */
#define IS(k, c) _mm256_cmpeq_epi8(v##k, _mm256_set1_epi8(c))
    for (int more = 1; more && G.values_end - vp > 8; p += 32) {
        V v0 = load32(p), v1 = load32(p + 1), v2 = load32(p + 2), v3 = load32(p + 3), v4 = load32(p + 4);
        V is_true = _mm256_and_si256(_mm256_and_si256(IS(0, 't'), IS(1, 'r')), _mm256_and_si256(IS(2, 'u'), IS(3, 'e')));
        V is_null = _mm256_and_si256(_mm256_and_si256(IS(0, 'n'), IS(1, 'u')), _mm256_and_si256(IS(2, 'l'), IS(3, 'l')));
        V is_false = _mm256_and_si256(_mm256_and_si256(IS(0, 'f'), IS(1, 'a')), _mm256_and_si256(_mm256_and_si256(IS(2, 'l'), IS(3, 's')), IS(4, 'e')));
        uint64_t t = (uint32_t)_mm256_movemask_epi8(is_true), n = (uint32_t)_mm256_movemask_epi8(is_null), f = (uint32_t)_mm256_movemask_epi8(is_false);
        uint64_t commas = eq_mask(v0, _mm256_set1_epi8(',')), closing = eq_mask(v0, _mm256_set1_epi8(']'));
        trues = trues >> 32 | t << 4;
        nulls = nulls >> 32 | n << 4;
        falses = falses >> 32 | f << 5;
        starts = starts >> (at == p ? 0 : 32) | commas << (1 + gap);
        blanks = blanks >> 32 | commas << 1;
        uint64_t ends = trues | nulls | falses;
        /* where something else is than there has to be: a separator behind each of them, and the next one behind that */
        uint32_t wrong = (uint32_t)((commas | closing) ^ ends) | (uint32_t)(starts & ~(t | n | f)) | (gap ? (uint32_t)blanks & ~eq_mask(v0, _mm256_set1_epi8(' ')) : 0);
        uint32_t valid = (uint32_t)ends;
        if (UNLIKELY((wrong | closing) != 0)) {
            valid &= wrong != 0 ? (wrong & (0 - wrong)) - 1 : 0xFFFFFFFFu;
            closing &= valid;
            valid &= (uint32_t)(closing ^ (closing - 1));       /* nothing after the end of the list */
            more = 0;
            if (valid == 0) {
                break;
            }
        }
        /* at most 8 of them end in a block.  All three objects are immortal. */
        V which_true = _mm256_set1_epi64x(_pext_u32((uint32_t)trues, valid)), which_null = _mm256_set1_epi64x(_pext_u32((uint32_t)nulls, valid));
        V bits = _mm256_setr_epi64x(1, 2, 4, 8);
        for (int i = 0; i < 8; i += 4) {
            V x = _mm256_blendv_epi8(no, none, _mm256_cmpeq_epi64(_mm256_and_si256(which_null, bits), bits));
            store32(vp + i, _mm256_blendv_epi8(x, yes, _mm256_cmpeq_epi64(_mm256_and_si256(which_true, bits), bits)));
            bits = _mm256_slli_epi64(bits, 4);
        }
        vp += (uint32_t)_mm_popcnt_u32(valid);
        at = p + (63 - clz64(valid));
    }
#undef IS
    ps->top = vp;
    return at;
}

/* ---------------------------------------------------------------- containers */

INLINE PyObject *new_list(PyObject **src, size_t n)
{
    PyObject **items = NULL;
    if (n != 0) {
        if (LIKELY(n <= SMALL_REQUEST_THRESHOLD / sizeof(PyObject *))) {
            items = mem_alloc(SIZE_CLASS(n * sizeof(PyObject *)));
            if (UNLIKELY(items == NULL)) {
                return PyErr_NoMemory();
            }
            for (size_t i = 0; i < n; i += 2) {  /* blocks are multiples of 16 bytes */
                store16(items + i, load16(src + i));
            }
        }
        else {
            items = PyMem_Malloc(n * sizeof(PyObject *));
            if (UNLIKELY(items == NULL)) {
                return PyErr_NoMemory();
            }
            memcpy(items, src, n * sizeof(PyObject *));
        }
    }
    PyListObject *op = freelist_pop(&G.fl->lists);
    if (op == NULL) {
        PyGC_Head *gc = obj_alloc(SIZE_CLASS(sizeof(PyGC_Head) + sizeof(PyListObject)));
        if (UNLIKELY(gc == NULL)) {
            PyMem_Free(items);
            return PyErr_NoMemory();
        }
        op = (PyListObject *)(gc + 1);
        G.fresh++;
    }
    init_object(op, &PyList_Type);
    op->ob_base.ob_size = (Py_ssize_t)n;
    op->ob_item = items;
    op->allocated = (Py_ssize_t)n;
    gc_track(op);
    return (PyObject *)op;
}

/* Takes over the caller's reference to keys, and values; on failure leaves both alone. */
INLINE PyObject *new_dict(PyDictKeysObject *keys, PyDictValues *values, size_t used)
{
    PyDictObject *op = freelist_pop(&G.fl->dicts);
    if (op == NULL) {
        PyGC_Head *gc = obj_alloc(SIZE_CLASS(sizeof(PyGC_Head) + sizeof(PyDictObject)));
        if (UNLIKELY(gc == NULL)) {
            return PyErr_NoMemory();
        }
        op = (PyDictObject *)(gc + 1);
        G.fresh++;
    }
    init_object(op, &PyDict_Type);
    op->ma_used = (Py_ssize_t)used;
    op->_ma_watcher_tag = 0;
    op->ma_keys = keys;
    op->ma_values = values;
    gc_track(op);
    return (PyObject *)op;
}

/* These three mirror private definitions in Objects/dictobject.c. */
#define LOG2_MIN_TABLE 3                                            /* PyDict_LOG_MINSIZE */
#define PERTURB_SHIFT 5
#define USABLE(log2_size) ((((size_t)1 << (log2_size)) << 1) / 3)   /* USABLE_FRACTION */

/* A dict that shares the key table of its layout: new_dict_with_shared_keys() plus the values. */
INLINE PyObject *dict_from_layout(PyDictKeysObject *dk, PyObject **src, size_t n)
{
    size_t order_bytes = (n + 7) & ~(size_t)7;
    PyDictValues *v = mem_alloc(SIZE_CLASS((n + 1) * sizeof(PyObject *) + order_bytes));
    if (UNLIKELY(v == NULL)) {
        return PyErr_NoMemory();
    }
    v->capacity = (uint8_t)n;
    v->size = (uint8_t)n;
    v->embedded = 0;
    v->valid = 1;
    for (size_t i = 0; i < n; i += 2) {  /* an odd count spills into the order array, written next */
        store16(v->values + i, load16(src + i));
    }
    uint8_t *order = (uint8_t *)(v->values + n);
    for (size_t i = 0; i < order_bytes; i += 8) {
        memcpy(order + i, IOTA + i, 8);
    }
    PyObject *op = new_dict(dk, v, n);
    if (UNLIKELY(op == NULL)) {
        PyMem_Free(v);
        return NULL;
    }
    dk->dk_refcnt++;
    return op;
}

INLINE size_t index_bytes_log2(uint8_t log2_size)
{
    return log2_size < 8 ? log2_size : log2_size < 16 ? log2_size + 1 : log2_size < 32 ? log2_size + 2 : log2_size + 3;
}

/* An empty key table with room for n string keys. */
static PyDictKeysObject *new_key_table(size_t n)
{
    uint8_t lg = LOG2_MIN_TABLE;
    while (USABLE(lg) < n) {
        lg++;
    }
    size_t lgi = index_bytes_log2(lg), usable = USABLE(lg);
    size_t bytes = sizeof(PyDictKeysObject) + ((size_t)1 << lgi) + usable * sizeof(PyDictUnicodeEntry);
    PyDictKeysObject *dk = bytes <= SMALL_REQUEST_THRESHOLD ? mem_alloc(SIZE_CLASS(bytes)) : PyMem_Malloc(bytes);
    if (dk == NULL) {
        PyErr_NoMemory();
        return NULL;
    }
    dk->dk_refcnt = 1;
    dk->dk_log2_size = lg;
    dk->dk_log2_index_bytes = (uint8_t)lgi;
    dk->dk_kind = DICT_KEYS_UNICODE;
    dk->dk_version = 0;
    dk->dk_usable = (Py_ssize_t)usable;
    dk->dk_nentries = 0;
    if (LIKELY(lg <= 5)) {      /* too small for calls */
        for (size_t i = 0; i < (size_t)1 << lgi; i += 8) {
            memset(dk->dk_indices + i, 0xFF, 8);
        }
        for (size_t i = 0; i < usable; i++) {
            store16(dk->dk_indices + ((size_t)1 << lgi) + i * sizeof(PyDictUnicodeEntry), _mm_setzero_si128());
        }
    }
    else {
        memset(dk->dk_indices, 0xFF, (size_t)1 << lgi);
        memset(dk->dk_indices + ((size_t)1 << lgi), 0, usable * sizeof(PyDictUnicodeEntry));
    }
    return dk;
}

/* The index table has entries of 1, 2, 4 or 8 bytes; `lg` is dk_log2_size, or 0 if known to be under 8. */
INLINE int64_t get_index(PyDictKeysObject *dk, size_t i, uint8_t lg)
{
    return lg < 8 ? ((int8_t *)dk->dk_indices)[i] : lg < 16 ? ((int16_t *)dk->dk_indices)[i]
         : lg < 32 ? ((int32_t *)dk->dk_indices)[i] : ((int64_t *)dk->dk_indices)[i];
}

INLINE void set_index(PyDictKeysObject *dk, size_t i, size_t ix, uint8_t lg)
{
    if (lg < 8) ((int8_t *)dk->dk_indices)[i] = (int8_t)ix;
    else if (lg < 16) ((int16_t *)dk->dk_indices)[i] = (int16_t)ix;
    else if (lg < 32) ((int32_t *)dk->dk_indices)[i] = (int32_t)ix;
    else ((int64_t *)dk->dk_indices)[i] = (int64_t)ix;
}

static int same_text(PyObject *a, PyObject *b)
{
    Py_ssize_t n = PyUnicode_GET_LENGTH(a);
    int kind = PyUnicode_KIND(a);
    return n == PyUnicode_GET_LENGTH(b) && kind == PyUnicode_KIND(b) &&
           equal_bytes(PyUnicode_DATA(a), PyUnicode_DATA(b), (size_t)n * (size_t)kind);
}

/* Number of the entry for key, or -1.  For tables of up to 85 keys. */
INLINE int64_t find_key(PyDictKeysObject *dk, PyObject *key)
{
    PyDictUnicodeEntry *entries = DK_UNICODE_ENTRIES(dk);
    size_t mask = ((size_t)1 << dk->dk_log2_size) - 1;
    Py_hash_t hash = ((PyASCIIObject *)key)->hash;
    size_t perturb = (size_t)hash, i = (size_t)hash & mask;
    for (;;) {
        int64_t at = get_index(dk, i, 0);
        if (at < 0) {
            return -1;
        }
        PyObject *k = entries[at].me_key;
        if (k == key || (((PyASCIIObject *)k)->hash == hash && same_text(k, key))) {
            return at;
        }
        perturb >>= PERTURB_SHIFT;
        i = (i * 5 + perturb + 1) & mask;
    }
}

/* Find key in the table, or add it as entry number `ix`.  Returns the entry's number. */
INLINE size_t find_or_add(PyDictKeysObject *dk, PyObject *key, size_t ix, uint8_t lg)
{
    PyDictUnicodeEntry *entries = DK_UNICODE_ENTRIES(dk);
    size_t mask = ((size_t)1 << dk->dk_log2_size) - 1;
    Py_hash_t hash = ((PyASCIIObject *)key)->hash;
    size_t perturb = (size_t)hash, i = (size_t)hash & mask;
    for (;;) {
        int64_t at = get_index(dk, i, lg);
        if (at < 0) {
            set_index(dk, i, ix, lg);
            Py_INCREF(key);
            entries[ix].me_key = key;
            return ix;
        }
        PyObject *k = entries[at].me_key;
        if (k == key || (((PyASCIIObject *)k)->hash == hash && same_text(k, key))) {
            return (size_t)at;
        }
        perturb >>= PERTURB_SHIFT;
        i = (i * 5 + perturb + 1) & mask;
    }
}

INLINE size_t fill_table(PyDictKeysObject *dk, KeyRef *keys, PyObject **src, size_t n, uint8_t lg)
{
    PyDictUnicodeEntry *entries = DK_UNICODE_ENTRIES(dk);
    size_t used = 0;
    for (size_t i = 0; i < n; i++) {
        size_t at = find_or_add(dk, keys[i].key, used, lg);
        if (UNLIKELY(at != used)) {     /* a repeated key: the last value wins, in the first one's place */
            PyObject *old = entries[at].me_value;
            entries[at].me_value = src[i];
            Py_DECREF(old);
            continue;
        }
        entries[used++].me_value = src[i];
    }
    return used;
}

/* An ordinary dict from n > 0 keys and values.  Consumes the references to the values, unless it fails.
   *unique tells whether the keys were distinct. */
NOINLINE PyObject *dict_from_pairs(KeyRef *keys, PyObject **src, size_t n, int *unique)
{
    PyDictKeysObject *dk = new_key_table(n);
    if (dk == NULL) {
        return NULL;
    }
    PyObject *op = new_dict(dk, NULL, 0);
    if (op == NULL) {
        PyMem_Free(dk);
        return NULL;
    }
    size_t used = dk->dk_log2_size < 8 ? fill_table(dk, keys, src, n, 0) : fill_table(dk, keys, src, n, dk->dk_log2_size);
    dk->dk_usable -= (Py_ssize_t)used;
    dk->dk_nentries = (Py_ssize_t)used;
    ((PyDictObject *)op)->ma_used = (Py_ssize_t)used;
    *unique = used == n;
    return op;
}

/* Turn a filled table into one that dicts can share.  With no usable entries left, CPython never adds a
   key to it: a dict that gains one is converted to an ordinary dict first. */
INLINE void make_shared(PyDictKeysObject *dk, size_t n)
{
    dk->dk_kind = DICT_KEYS_SPLIT;
    dk->dk_nentries = (Py_ssize_t)n;
    dk->dk_usable = 0;
}

static void release_table(PyDictKeysObject *dk)
{
    if (dk != NULL && --dk->dk_refcnt == 0) {
        PyDictUnicodeEntry *e = DK_UNICODE_ENTRIES(dk);
        for (Py_ssize_t i = 0; i < dk->dk_nentries; i++) {
            Py_DECREF(e[i].me_key);
        }
        PyMem_Free(dk);
    }
}

/* The key table for objects that end at this node. */
NOINLINE PyDictKeysObject *make_layout(Node *node)
{
    size_t n = node->depth;
    PyDictKeysObject *dk = new_key_table(n);
    if (dk == NULL) {
        return NULL;
    }
    Node *path[MAX_LEARN_KEYS];
    for (Node *p = node; p != &ROOT_NODE; p = p->parent) {
        path[p->depth - 1] = p;
    }
    for (size_t i = 0; i < n; i++) {
        find_or_add(dk, path[i]->key, i, 0);
    }
    if (n <= SHARED_KEYS_MAX_SIZE) {
        make_shared(dk, n);
    }
    else {
        dk->dk_nentries = (Py_ssize_t)n;
        dk->dk_usable -= (Py_ssize_t)n;     /* a template to copy */
    }
    node->dk = dk;
    return dk;
}

static void drop_later(PyObject *op);

/* The interned form of a key (a new reference).  Interned keys make d["key"] in Python code hit on identity.
   KEYS switches to the same object, so that comparisons here do too. */
static PyObject *intern_key(KeyRef *k)
{
    PyObject *key = Py_NewRef(k->key);
    PyUnicode_InternInPlace(&key);
    (void)PyObject_Hash(key);           /* make sure the hash is cached */
    Node *set = KEYS[k->hash >> (64 - KEYS_BITS)];
    for (int i = 0; i < 2; i++) {
        if (set[i].key == k->key && key != k->key) {
            drop_later(set[i].key);
            set[i].key = Py_NewRef(key);
        }
    }
    return key;
}

/* Replace the keys of a union by `old` (if any) plus those of an object.  Returns 0 if that is too many. */
static int extend_union(Union *u, PyDictKeysObject *old, KeyRef *keys, size_t n)
{
    size_t have = old != NULL ? (size_t)old->dk_nentries : 0;
    PyDictKeysObject *dk = new_key_table(have + n <= SHARED_KEYS_MAX_SIZE ? have + n : SHARED_KEYS_MAX_SIZE);
    if (dk == NULL) {
        PyErr_Clear();
        return 0;
    }
    size_t used = 0;
    for (size_t i = 0; i < have; i++) {
        find_or_add(dk, DK_UNICODE_ENTRIES(old)[i].me_key, used++, 0);
    }
    for (size_t i = 0; i < n; i++) {
        PyObject *key = intern_key(&keys[i]);
        int fits = 1;
        if (find_key(dk, key) < 0) {
            fits = used < SHARED_KEYS_MAX_SIZE;
            if (fits) {
                find_or_add(dk, key, used++, 0);
            }
        }
        Py_DECREF(key);
        if (!fits) {
            make_shared(dk, used);
            release_table(dk);
            release_table(u->dk);
            u->dk = NULL;
            return 0;
        }
    }
    make_shared(dk, used);
    release_table(u->dk);
    u->dk = dk;
    return 1;
}

static int too_long_to_keep(const KeyRef *keys, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        if (UNLIKELY(keys[i].len > MAX_LEARN_LEN)) {
            return 1;
        }
    }
    return 0;
}

/* A dict for an object without a learned layout that shares the key table of its place: like an instance
   that lacks some of the attributes its class has seen.  Consumes the references to the values.  Returns
   NULL if that is not possible, with an exception only if out of memory. */
NOINLINE PyObject *dict_from_union(Hint *hint, KeyRef *keys, PyObject **src, size_t n, int *unique)
{
    Union *u = hint->fields;
    if (u == NULL) {
        hint->fields = &MET_ONCE;
        return NULL;
    }
    if (u == &MET_ONCE) {
        if (too_long_to_keep(keys, n)) {
            return NULL;
        }
        if (G.union_count == UNION_LIMIT) {
            G.flush_pending = 1;
            return NULL;
        }
        u = hint->fields = &UNIONS[G.union_count++];
        *u = (Union){NULL, 0, 0};
        if (!extend_union(u, NULL, keys, n)) {
            return NULL;
        }
    }
    if (u->dk == NULL) {
        return NULL;
    }
    uint8_t at[SHARED_KEYS_MAX_SIZE];
    for (;;) {
        size_t known = 0;
        for (size_t i = 0; i < n; i++) {
            int64_t ix = find_key(u->dk, keys[i].key);
            at[i] = (uint8_t)ix;
            known += ix >= 0;
        }
        if (LIKELY(known == n)) {
            break;
        }
        if (too_long_to_keep(keys, n)) {
            return NULL;
        }
        if (2 * known < n && ++u->restarts > 8) {   /* unrelated objects */
            release_table(u->dk);
            u->dk = NULL;
            return NULL;
        }
        if (!extend_union(u, 2 * known < n ? NULL : u->dk, keys, n)) {
            return NULL;
        }
    }
    PyDictKeysObject *dk = u->dk;
    size_t cap = (size_t)dk->dk_nentries;
    if (cap > (n <= 5 ? 12u : n <= 10 ? 21u : 30u)) {
        return NULL;                /* so sparse that a table of its own takes less memory */
    }
    size_t order_bytes = (cap + 7) & ~(size_t)7;
    PyDictValues *v = mem_alloc(SIZE_CLASS((cap + 1) * sizeof(PyObject *) + order_bytes));
    if (v == NULL) {
        return PyErr_NoMemory();
    }
    PyObject *op = new_dict(dk, v, n);
    if (op == NULL) {
        PyMem_Free(v);
        return NULL;
    }
    dk->dk_refcnt++;
    memset(v->values, 0, cap * sizeof(PyObject *));
    uint8_t *order = (uint8_t *)(v->values + cap);
    size_t used = 0;
    for (size_t i = 0; i < n; i++) {
        PyObject **slot = &v->values[at[i]], *old = *slot;
        *slot = src[i];
        if (LIKELY(old == NULL)) {
            order[used++] = at[i];
        }
        else {                      /* a repeated key */
            Py_DECREF(old);
        }
    }
    v->capacity = (uint8_t)cap;
    v->size = (uint8_t)used;
    v->embedded = 0;
    v->valid = 1;
    ((PyDictObject *)op)->ma_used = (Py_ssize_t)used;
    *unique = used == n;
    return op;
}

/* Too many keys to share a table: copy the finished one and fill in the values. */
NOINLINE PyObject *dict_from_template(PyDictKeysObject *tpl, PyObject **src, size_t n)
{
    size_t head = sizeof(PyDictKeysObject) + ((size_t)1 << tpl->dk_log2_index_bytes);
    size_t usable = USABLE(tpl->dk_log2_size);
    size_t bytes = head + usable * sizeof(PyDictUnicodeEntry);
    PyDictKeysObject *dk = PyMem_Malloc(bytes);
    if (dk == NULL) {
        return PyErr_NoMemory();
    }
    memcpy(dk, tpl, head);
    dk->dk_refcnt = 1;
    PyObject *op = new_dict(dk, NULL, n);
    if (op == NULL) {
        PyMem_Free(dk);
        return NULL;
    }
    PyDictUnicodeEntry *from = DK_UNICODE_ENTRIES(tpl), *to = DK_UNICODE_ENTRIES(dk);
    for (size_t i = 0; i < n; i++) {
        PyObject *key = from[i].me_key;
        Py_INCREF(key);
        to[i].me_key = key;
        to[i].me_value = src[i];
    }
    memset(to + n, 0, (usable - n) * sizeof(PyDictUnicodeEntry));
    return op;
}

/* ---------------------------------------------------------------- learned layouts */

INLINE uint64_t mix(uint64_t a, uint64_t b)
{
    uint64_t hi, lo = mul128(a, b, &hi);
    return lo ^ hi;
}

/* Hash of a key as written in the document.  Reads 8 bytes if it is shorter than that.  The secret keeps others
   from finding many keys with the same hash. */
INLINE uint64_t raw_hash(const uint8_t *s, size_t n)
{
    const uint64_t k0 = G.secret[0], k1 = G.secret[1];
    uint64_t a, b;
    if (n < 8) {
        a = _bzhi_u64(load_u64(s), (uint32_t)n * 8);
        b = 0;
    }
    else {
        uint64_t h = 0;
        size_t left = n;
        for (; left > 16; left -= 16, s += 16) {
            h = mix(load_u64(s) ^ k0 ^ h, load_u64(s + 8) ^ k1);
        }
        /* the last 8 to 16 bytes, overlapping what came before */
        a = (left >= 8 ? load_u64(s) : load_u64(s + left - 16)) ^ h;
        b = load_u64(s + left - 8);
    }
    return mix(a ^ k0 ^ n, b ^ k1);
}

/* Nodes are also found by predecessor and the first bytes of the text at p, which starts with the opening
   quote.  This uses up to 7 bytes of the name, so unlike raw_hash() it need not know where the name ends. */
INLINE uint64_t aside_tag(const Node *prev, const uint8_t *p)
{
    uint64_t x = load_u64(p + 1), q = x ^ 0x2222222222222222ull;
    uint64_t quote = (q - 0x0101010101010101ull) & ~q & 0x8080808080808080ull;
    x &= (quote ^ (quote - 1)) >> 8;
    return (x ^ (uint64_t)(uintptr_t)prev) * 0x9E3779B97F4A7C15ull;
}

INLINE Node *aside_get(uint64_t tag)
{
    size_t i = tag >> (64 - ASIDE_BITS);
    return ASIDE[i].tag == tag && ASIDE[i].node != NULL ? ASIDE[i].node : &END_NODE;
}

INLINE void aside_put(uint64_t tag, Node *nd)
{
    size_t i = tag >> (64 - ASIDE_BITS);
    ASIDE[i].tag = tag;
    ASIDE[i].node = nd;
}

/* Compare n bytes.  Up to 31 more must be readable on both sides. */
INLINE int same_bytes(const uint8_t *a, const uint8_t *b, size_t n)
{
    for (size_t i = 0; i < n; i += 32) {
        if (differ(a + i, b + i, low_bits(n - i < 32 ? (uint32_t)(n - i) : 32)) != 0) {
            return 0;
        }
    }
    return 1;
}

INLINE uint32_t node_len(const Node *nd) { return nd->len & ~IN_IMAGE; }

/* Whether a node matches at p beyond the 32 bytes that its mask covers, if there is more to it. */
static int rest_matches(const Parser *ps, const Node *nd, const uint8_t *p)
{
    uint32_t len = node_len(nd);
    if (len == 0 || len > (size_t)(ps->end - p) || (len > 32 && !same_bytes(p + 32, nd->full + 32, len - 32))) {
        return 0;
    }
    return nd->kind == 0 ||     /* else its text is only an image: compare the characters themselves */
           (nd->kind == (uint32_t)ps->kind && equal_bytes(chars_at(ps, p + 1), nd->chars, (size_t)nd->name_len * nd->kind));
}

INLINE int node_matches(const Parser *ps, const Node *nd, const uint8_t *p)
{
    return differ(p, nd->text, nd->mask) == 0 && (LIKELY(nd->len - 1 < 32) || rest_matches(ps, nd, p));
}

/* Whether a node has this name. */
INLINE int same_name(const Node *nd, const KeyRef *k)
{
    return nd->hash == k->hash && nd->name_len == k->len && nd->kind == k->kind &&
           (LIKELY(k->kind == 0) ? same_bytes(nd->full + 1, k->raw, k->len)
                                 : equal_bytes(nd->chars, k->chars, (size_t)k->len * k->kind));
}

INLINE uint64_t trans_hash(Node *parent, uint64_t hash)
{
    return (hash ^ (uint64_t)(uintptr_t)parent) * 0x9E3779B97F4A7C15ull;
}

INLINE uint64_t *trans_filter(uint64_t h, uint64_t *bit)
{
    *bit = 1ull << (h >> 32 & 63);
    return &TRANS_FILTER[h >> 38 & 127];
}

/* The learned successor of `parent` with this name; NULL if there is none. */
static Node *find_child(Node *parent, const KeyRef *k)
{
    uint64_t h = trans_hash(parent, k->hash), bit;
    if (!(*trans_filter(h, &bit) & bit)) {
        return NULL;
    }
    size_t at = h >> (64 - TRANS_BITS);
    for (int i = 0; i < MAX_PROBES; i++) {
        Node *nd = TRANS[(at + i) & ((1 << TRANS_BITS) - 1)];
        if (nd == NULL) {
            break;
        }
        if (nd->parent == parent && same_name(nd, k)) {
            return nd;
        }
    }
    return NULL;
}

/* Set what the node expects between the key's closing quote and the value. */
static void set_glue(Node *nd, const uint8_t *glue, uint32_t glue_len)
{
    uint32_t at = nd->name_len + 2, len = at + glue_len;
    memcpy(nd->full + at, glue, glue_len);
    nd->len = nd->kind != 0 ? len | IN_IMAGE : len;
    nd->mask = low_bits(len);
    if (nd->full != nd->text) {
        memcpy(nd->text, nd->full, len < 32 ? len : 32);
    }
}

/* Make sure the node expects this spacing, if there is any prediction. */
INLINE void check_glue(Node *nd, const uint8_t *glue, uint32_t glue_len)
{
    uint32_t at = nd->name_len + 2;
    if (glue_len != 0 && (node_len(nd) != at + glue_len || memcmp(nd->full + at, glue, glue_len) != 0)) {
        set_glue(nd, glue, glue_len);
    }
}

/* Fill in a blank node, except for its key.  Returns -1 if out of memory (without an exception). */
static int init_node(Parser *ps, Node *nd, KeyRef *k)
{
    memset(nd, 0, sizeof(*nd));
    nd->next = nd->child.first = &END_NODE;
    size_t room = (size_t)k->len + 2 + MAX_GLUE, wide = (size_t)k->len * k->kind;
    nd->full = nd->text;
    if (room + wide > sizeof(nd->text)) {
        room += 32;             /* for same_bytes() */
        nd->full = PyMem_RawMalloc(room + wide);
        if (nd->full == NULL) {
            return -1;
        }
        memset(nd->full, 0, room);
    }
    if (wide != 0) {
        nd->kind = k->kind;
        nd->chars = memcpy(nd->full + room, k->chars, wide);
    }
    nd->name_len = k->len;
    nd->full[0] = '"';
    memcpy(nd->full + 1, k->raw, k->len);
    nd->full[k->len + 1] = '"';
    if (ps->glue_len != 0) {
        set_glue(nd, ps->glue, ps->glue_len);
    }
    nd->hash = k->hash;
    return 0;
}

static Node *add_child(Parser *ps, Node *parent, KeyRef *k)
{
    if (G.node_count >= NODE_LIMIT || G.node_bytes >= NODE_BYTES) {
        G.flush_pending = 1;    /* relearn from scratch, but not in the middle of a document */
        return NULL;
    }
    if (G.node_block_left == 0) {
        Node *b = PyMem_RawMalloc(64 * sizeof(Node) + 64);
        if (b == NULL) {
            return NULL;
        }
        G.node_blocks[G.node_block_count++] = b;
        G.node_block = (Node *)(((uintptr_t)b + 63) & ~(uintptr_t)63);
        G.node_block_left = 64;
    }
    uint64_t h = trans_hash(parent, k->hash), bit;
    size_t at = h >> (64 - TRANS_BITS);
    int probes = 0;
    while (TRANS[at] != NULL) {
        at = (at + 1) & ((1 << TRANS_BITS) - 1);
        if (++probes == MAX_PROBES) {
            return NULL;
        }
    }
    Node *nd = G.node_block;
    if (init_node(ps, nd, k) < 0) {
        return NULL;
    }
    G.node_block++;
    G.node_block_left--;
    G.node_count++;
    G.node_bytes += (size_t)k->len * (1 + k->kind);
    nd->key = intern_key(k);
    nd->parent = parent;
    nd->depth = parent->depth + 1;
    *trans_filter(h, &bit) |= bit;
    TRANS[at] = nd;
    return nd;
}

/* Record a fingerprint.  Returns how often it has been met, this time included; at most 63. */
INLINE uint32_t sightings(uint64_t h)
{
    uint32_t *slot = &SEEN[h & ((1 << SEEN_BITS) - 1)], tag = (uint32_t)(h >> 32) & ~63u;
    uint32_t count = (*slot & ~63u) == tag ? *slot & 63 : 0;
    count += count < 63;
    *slot = tag | count;
    return count;
}

/* Learn a sequence of distinct keys, normally the second time it shows up.  That costs as much as reading it several
   times the slow way.  So when there are so many that they do not fit, only learn those that are more frequent. */
static void learn(Parser *ps, KeyRef *keys, size_t n, Hint *hint)
{
    uint64_t sig = n;
    for (size_t i = 0; i < n; i++) {
        if (UNLIKELY(keys[i].len > MAX_LEARN_LEN)) {
            return;
        }
        sig = (sig << 9 | sig >> 55) + keys[i].hash;
    }
    if (sightings(mix(sig, 0x8EBC6AF09C88C6E3ull)) < G.patience || ps->glue_len == 0) {
        return;
    }
    Node *nd = &ROOT_NODE;
    for (size_t i = 0; i < n; i++) {
        Node *child = find_child(nd, &keys[i]);
        if (child == NULL && (child = add_child(ps, nd, &keys[i])) == NULL) {
            return;
        }
        if (nd != &ROOT_NODE) {
            nd->next = child;
        }
        else {
            hint->first = child;
        }
        nd = child;
    }
}

/* Forget everything learned.  Only between documents. */
static void flush_layouts(void)
{
    for (size_t b = 0; b < G.node_block_count; b++) {
        Node *nodes = (Node *)(((uintptr_t)G.node_blocks[b] + 63) & ~(uintptr_t)63);
        size_t n = b + 1 < G.node_block_count ? 64 : 64 - G.node_block_left;
        for (size_t i = 0; i < n; i++) {
            Node *nd = &nodes[i];
            release_table(nd->dk);
            if (nd->full != nd->text) {
                PyMem_RawFree(nd->full);
            }
            Py_DECREF(nd->key);
        }
        PyMem_RawFree(G.node_blocks[b]);
    }
    for (size_t i = 0; i < G.union_count; i++) {
        release_table(UNIONS[i].dk);
    }
    G.node_block_count = G.node_block_left = G.node_count = G.node_bytes = G.union_count = 0;
    if (!G.flush_pending) {
        G.patience = 2;
    }
    else if (G.patience < MAX_PATIENCE) {
        G.patience *= 2;
    }
    G.flush_pending = 0;
    G.root_hint = G.no_hint = DICTIONARY.child = (Hint){&END_NODE, NULL, 0, 0, 0};
    memset(TRANS, 0, sizeof(TRANS));
    memset(TRANS_FILTER, 0, sizeof(TRANS_FILTER));
    memset(SEEN, 0, sizeof(SEEN));
    memset(ASIDE, 0, sizeof(ASIDE));
    for (size_t i = 0; i < (1 << KEYS_BITS); i++) {
        KEYS[i][0].child = KEYS[i][1].child = (Hint){&END_NODE, NULL};
    }
}

/* ---------------------------------------------------------------- keys, the slow way */

/* Drop a reference once the current document is done: KeyRefs may still refer to the object. */
static void drop_later(PyObject *op)
{
    if (op == NULL) {
        return;
    }
    if (G.dead_count == G.dead_cap) {
        size_t cap = G.dead_cap * 2 + 64;
        PyObject **p = PyMem_RawRealloc(G.dead, cap * sizeof(PyObject *));
        if (p == NULL) {
            return;     /* leak it: the only safe choice */
        }
        G.dead = p;
        G.dead_cap = cap;
    }
    G.dead[G.dead_count++] = op;
}

static void drop_dead(void)
{
    while (G.dead_count != 0) {
        Py_DECREF(G.dead[--G.dead_count]);
    }
}

static void forget_key(Node *k)
{
    drop_later(k->key);
    if (k->full != k->text) {
        PyMem_RawFree(k->full);
    }
    memset(k, 0, sizeof(*k));
    k->full = k->text;
    k->next = k->child.first = &END_NODE;
}

/* Read the key at *pp without a (correct) prediction and move *pp to its value.  Returns the first byte of
   the name that is not plain text, or the closing quote if there is none; NULL on failure. */
INLINE const uint8_t *scan_key(Parser *ps, const uint8_t **pp, KeyRef *out, int with_hash)
{
    const uint8_t *open = skip_ws(*pp);
    if (*open != '"') {
        fail(ps, open, "Expecting property name enclosed in double quotes");
        return NULL;
    }
    const uint8_t *s = open + 1, *e = s, *odd = NULL;
    uint32_t high = 0;          /* nonzero if there is a non-ASCII byte */
    for (;; e += 32) {
        V v = load32(e);
        uint32_t stop = stop_mask(v), top = (uint32_t)_mm256_movemask_epi8(v);
        if (odd == NULL && (stop | top) != 0) {
            odd = e + ctz32(stop | top);
            if (LIKELY(*odd == '"')) {
                e = odd;
                break;
            }
        }
        /* backslashes only matter here if they come before a quote or another backslash */
        uint32_t slash = eq_mask(v, _mm256_set1_epi8('\\'));
        if ((slash << 1 & stop) == 0 && slash >> 31 == 0) {
            stop &= ~slash;
        }
        for (; stop != 0; stop &= stop - 1) {
            uint32_t i = ctz32(stop);
            if (e[i] == '"') {
                high |= top & low_bits(i);
                e += i;
                goto closed;
            }
            if (e + i >= ps->end || (e[i] == '\\' && e + i + 1 >= ps->end)) {
                fail(ps, open, "Unterminated string starting at");
                return NULL;
            }
            if (e[i] != '\\') {
                fail(ps, e + i, "Invalid control character at");
                return NULL;
            }
            /* skip the character after the backslash */
            if (i == 31) {
                e++;
            }
            else {
                stop &= ~(2u << i);
            }
        }
        high |= top;
    }
closed:;
    size_t n = (size_t)(e - s);
    const uint8_t *colon = skip_ws(e + 1);
    if (UNLIKELY(*colon != ':')) {
        fail(ps, colon, "Expecting ':' delimiter");
        return NULL;
    }
    const uint8_t *value = skip_ws(colon + 1);
    size_t glue_len = (size_t)(value - (e + 1));
    if (LIKELY(glue_len <= sizeof(ps->glue))) {
        memcpy(ps->glue, e + 1, sizeof(ps->glue));
        ps->glue_len = (uint32_t)glue_len;
    }
    else {
        ps->glue_len = 0;
    }
    *pp = value;
    if (UNLIKELY(n > UINT32_MAX / 2)) {
        fail(ps, open, "Key too long");
        return NULL;
    }
    out->raw = s;
    out->len = (uint32_t)n;
    out->kind = 0;
    if (!with_hash) {
        return odd;
    }
    if (LIKELY(high == 0 || ps->chars == NULL)) {
        out->hash = raw_hash(s, n);
    }
    else {      /* the image does not tell the name */
        size_t bytes = n * (size_t)ps->kind;
        out->kind = (uint16_t)ps->kind;
        out->chars = chars_at(ps, s);
        uint8_t copy[8] = {0};
        out->hash = raw_hash(bytes < 8 ? memcpy(copy, out->chars, bytes) : out->chars, bytes);
    }
    return odd;
}

/* A new string for a scanned key, with its hash. */
INLINE PyObject *key_str(Parser *ps, const uint8_t *s, size_t n, const uint8_t *odd)
{
    PyObject *str;
    if (LIKELY(odd == s + n)) {
        str = ascii_str(s, n);
        if (LIKELY(str != NULL && G.sip13_ok && n - 1 < SIP_MAXLEN)) {
            ((PyASCIIObject *)str)->hash = sip13(s, n);
            return str;
        }
    }
    else {
        const uint8_t *after;
        str = string_slow(ps, s, odd, &after);
    }
    if (str != NULL && ((PyASCIIObject *)str)->hash == -1) {
        (void)PyObject_Hash(str);   /* cached in the string, for the dict code */
    }
    return str;
}

/* Find or make the string for a scanned key.  Returns -1 on failure. */
INLINE int resolve_key(Parser *ps, KeyRef *k, const uint8_t *odd, Hint **hint)
{
    const uint8_t *s = k->raw;
    size_t n = k->len, slot = k->hash >> (64 - KEYS_BITS);
    Node *set = KEYS[slot];
    for (int i = 0; i < 2; i++) {
        Node *nd = &set[i];
        if (KEYS_HASH[slot][i] == k->hash && nd->key != NULL && same_name(nd, k)) {
            check_glue(nd, ps->glue, ps->glue_len);
            KEYS_LAST[slot] = (uint8_t)i;
            aside_put(aside_tag(&GENERIC, s - 1), nd);
            k->key = nd->key;
            *hint = &nd->child;
            return 0;
        }
    }
    PyObject *str = key_str(ps, s, n, odd);
    if (str == NULL) {
        return -1;
    }
    k->key = str;
    *hint = &G.no_hint;
    /* Remember keys that occur again, but do not let one-time keys push them out. */
    if (n <= KEYS_MAXLEN && sightings(k->hash) > 1) {
        int way = !KEYS_LAST[slot];
        Node *nd = &set[way];
        forget_key(nd);
        if (init_node(ps, nd, k) == 0) {
            nd->key = str;
            KEYS_HASH[slot][way] = k->hash;
            KEYS_LAST[slot] = (uint8_t)way;
            aside_put(aside_tag(&GENERIC, s - 1), nd);
            *hint = &nd->child;
            return 0;
        }
        nd->full = nd->text;
    }
    k->owned = 1;
    return 0;
}

/* Returns how many keys there were to release: those that had not been known. */
static size_t release_keys(KeyRef *keys, size_t n)
{
    size_t owned = 0;
    for (size_t i = 0; i < n; i++) {
        if (keys[i].owned) {
            Py_DECREF(keys[i].key);
            owned++;
        }
    }
    return owned;
}

NOINLINE int grow_keys(void)
{
    size_t cap = G.keys_cap * 2;
    KeyRef *p = PyMem_RawRealloc(G.keys, cap * sizeof(KeyRef));
    if (p == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    G.keys = p;
    G.keys_cap = cap;
    return 0;
}

/* Room for one more key of the current unlearned object.  Fill it in field by field: copying a KeyRef that
   was just written would stall on the CPU's store buffer. */
INLINE KeyRef *new_key(Parser *ps)
{
    if (UNLIKELY(ps->nkeys == G.keys_cap) && grow_keys() < 0) {
        return NULL;
    }
    return &G.keys[ps->nkeys++];
}

/* The object being parsed leaves the learned layouts after `last`: list the keys it has so far. */
static int unlearned(Parser *ps, Node *last)
{
    Node *path[MAX_LEARN_KEYS];
    size_t n = last->depth;
    for (Node *p = last; p != &ROOT_NODE; p = p->parent) {
        path[p->depth - 1] = p;
    }
    for (size_t i = 0; i < n; i++) {
        KeyRef *k = new_key(ps);
        if (k == NULL) {
            return -1;
        }
        k->key = path[i]->key;
        k->raw = path[i]->full + 1;
        k->chars = path[i]->chars;
        k->hash = path[i]->hash;
        k->len = path[i]->name_len;
        k->kind = (uint16_t)path[i]->kind;
        k->owned = 0;
    }
    return 0;
}

/* `node` turned out to be the successor of `prev`: expect it there next time. */
INLINE Node *follow(Frame *fp, Node *prev, Node *node)
{
    if (prev == &ROOT_NODE) {
        fp->first = node;
    }
    else {
        prev->next = node;
    }
    return node;
}

/* Some objects are not records but dictionaries: their keys are identifiers, names or words that hardly ever occur
   twice.  After MANY_STRANGERS unknown keys in a row, do not bother to look for the other keys of an object or to
   remember them.  Do the same from the start for objects in places where nearly all keys have been unknown, except for
   every 16th, to notice if that changes. */
#define MANY_STRANGERS 24

INLINE int starts_dictionary(const Hint *hint)
{
    const Union *u = hint->fields;
    return u != NULL && UNLIKELY(u->strangers >= 2 * MANY_STRANGERS) && ++G.turn % 16 != 0;
}

/* An object with n keys has been parsed as usual, and `unknown` of them were not known. */
INLINE void count_strangers(Union *u, size_t n, size_t unknown)
{
    int32_t score = u->strangers + (int32_t)unknown - 8 * (int32_t)(n - unknown);
    u->strangers = score < 0 ? 0 : score > 256 ? 256 : score;
}

/* other_key() for a dictionary. */
NOINLINE Node *one_time_key(Parser *ps, const uint8_t **pp)
{
    KeyRef raw, *k;
    const uint8_t *odd = scan_key(ps, pp, &raw, 0);
    if (UNLIKELY(odd == NULL)) {
        return NULL;
    }
    PyObject *str = key_str(ps, raw.raw, raw.len, odd);
    if (UNLIKELY(str == NULL)) {
        return NULL;
    }
    if (UNLIKELY((k = new_key(ps)) == NULL)) {
        Py_DECREF(str);
        return NULL;
    }
    k->key = str;
    k->owned = 1;
    return &DICTIONARY;
}

/* other_key() for a key that has to be read. */
NOINLINE Node *new_or_changed_key(Parser *ps, Frame *fp, Node *prev, const uint8_t **pp)
{
    KeyRef raw, *k;
    const uint8_t *odd = scan_key(ps, pp, &raw, 1);
    if (UNLIKELY(odd == NULL)) {
        return NULL;
    }
    if (prev != &GENERIC) {
        Node *node = find_child(prev, &raw);
        if (node != NULL) {
            /* known after all; the spacing must have changed, or another successor was expected */
            check_glue(node, ps->glue, ps->glue_len);
            aside_put(aside_tag(prev, raw.raw - 1), node);
            return follow(fp, prev, node);
        }
        if (unlearned(ps, prev) < 0) {
            return NULL;
        }
    }
    if ((k = new_key(ps)) == NULL) {
        return NULL;
    }
    k->raw = raw.raw;
    k->hash = raw.hash;
    k->len = raw.len;
    k->kind = raw.kind;
    k->owned = 0;
    if (UNLIKELY(raw.kind != 0)) {
        k->chars = raw.chars;
    }
    if (UNLIKELY(resolve_key(ps, k, odd, &fp->key_hint) < 0)) {
        return NULL;
    }
    fp->strangers = k->owned && prev == &GENERIC ? fp->strangers + 1 : k->owned;
    return &GENERIC;
}

/* The key at *pp is not `nx`, which was expected after `prev`, or that is too long for one compare.  Moves *pp to the
   value.  Returns the node of the key, or GENERIC if the object leaves the learned layouts here or has done so before,
   or NULL on failure. */
NOINLINE Node *other_key(Parser *ps, Frame *fp, Node *prev, Node *nx, const uint8_t **pp)
{
    const uint8_t *p = *pp;
    if (prev == &GENERIC) {
        if (UNLIKELY(fp->strangers >= MANY_STRANGERS)) {
            return one_time_key(ps, pp);
        }
    }
    else if (prev == &ROOT_NODE && starts_dictionary(fp->hint)) {
        return one_time_key(ps, pp);
    }
    else {
        int hit = nx->len > 32 && node_matches(ps, nx, p);
        if (!hit) {
            nx = aside_get(aside_tag(prev, p));
            hit = nx->parent == prev && node_matches(ps, nx, p);
        }
        if (LIKELY(hit)) {
            *pp = p + node_len(nx);
            return follow(fp, prev, nx);
        }
    }
    nx = aside_get(aside_tag(&GENERIC, p));
    if (UNLIKELY(!node_matches(ps, nx, p))) {
        return new_or_changed_key(ps, fp, prev, pp);
    }
    /* a known key in an unexpected place */
    const uint8_t *glue = nx->full + nx->name_len + 2;
    uint32_t glue_len = node_len(nx) - nx->name_len - 2;
    *pp = p + node_len(nx);
    if (prev != &GENERIC) {
        KeyRef known = {nx->key, nx->full + 1, nx->chars, nx->hash, nx->name_len, (uint16_t)nx->kind, 0};
        Node *node = find_child(prev, &known);
        if (node != NULL) {
            check_glue(node, glue, glue_len);
            aside_put(aside_tag(prev, p), node);
            return follow(fp, prev, node);
        }
        if (unlearned(ps, prev) < 0) {
            return NULL;
        }
    }
    if (UNLIKELY(ps->glue_len == 0)) {
        ps->glue_len = glue_len;
        memcpy(ps->glue, glue, glue_len);
    }
    KeyRef *k = new_key(ps);
    if (k == NULL) {
        return NULL;
    }
    k->key = nx->key;
    k->raw = p + 1;
    k->hash = nx->hash;
    k->len = nx->name_len;
    k->kind = (uint16_t)nx->kind;
    k->owned = 0;
    if (UNLIKELY(nx->kind != 0)) {
        k->chars = chars_at(ps, p + 1);
    }
    fp->key_hint = &nx->child;
    fp->strangers = 0;
    return &GENERIC;
}

/* Finish an object that did not follow a learned layout.  Consumes its values on success. */
NOINLINE PyObject *close_unlearned(Parser *ps, Frame *f, PyObject **src, size_t n, int dictionary)
{
    KeyRef *keys = G.keys + ps->nkeys - n;
    int unique;
    PyObject *op = NULL;
    if (n <= SHARED_KEYS_MAX_SIZE && !dictionary) {
        op = dict_from_union(f->hint, keys, src, n, &unique);
        if (UNLIKELY(op == NULL) && PyErr_Occurred()) {
            return NULL;
        }
    }
    if (op == NULL && (op = dict_from_pairs(keys, src, n, &unique)) == NULL) {
        return NULL;
    }
    ps->nkeys -= n;
    if (unique && n <= MAX_LEARN_KEYS && !dictionary) {
        learn(ps, keys, n, f->hint);
    }
    size_t unknown = release_keys(keys, n);
    if (!dictionary && f->hint->fields != NULL && f->hint->fields != &MET_ONCE) {
        count_strangers(f->hint->fields, n, unknown);
    }
    return op;
}

/* ---------------------------------------------------------------- the parser */

/* Whitespace after a comma that is not what the frame expected.  Returns the next token and updates the
   expectation. */
NOINLINE const uint8_t *separator_ws(Frame *f, const uint8_t *p)
{
    const uint8_t *q = skip_ws(p);
    size_t n = (size_t)(q - p);
    f->ws = p;
    f->ws_len = n <= 32 ? (uint32_t)n : 0;      /* longer: do not predict, come here every time */
    f->ws_mask = low_bits(f->ws_len);
    if (n <= 1) {
        G.inline_ws_len = n && *p == ' ';
    }
    return q;
}

/* The value stack is full: make it larger.  Returns its new end, or NULL if out of memory. */
NOINLINE PyObject **grow_values(void)
{
    size_t used = (size_t)(G.values_end - G.values), cap = used * 2;
    PyObject **p = PyMem_RawRealloc(G.values, (cap + 4) * sizeof(PyObject *));
    if (p == NULL) {
        PyErr_NoMemory();
        return NULL;
    }
    G.values = p;
    G.values_end = p + cap;
    return p + used;
}

#define PUSH(value)                                                       \
    do {                                                                  \
        *vp++ = (value);                                                  \
        if (UNLIKELY(vp == G.values_end)) {                               \
            PyObject **moved = grow_values();                             \
            if (moved == NULL) goto failed;                               \
            vp = moved;                                                   \
        }                                                                 \
    } while (0)

/* Step over a comma's trailing whitespace, expecting the same as last time. */
#define AFTER_COMMA()                                                     \
    do {                                                                  \
        uint32_t ws_len = fp->ws_len;                                     \
        if (ws_len != 0) {                                                \
            if (LIKELY(differ(p, fp->ws, fp->ws_mask) == 0)) p += ws_len; \
            else p = separator_ws(fp, p);                                 \
        }                                                                 \
        else if (UNLIKELY(*p <= ' ')) p = separator_ws(fp, p);            \
    } while (0)

/* Whitespace after an opening bracket: the best guess for what follows this container's commas. */
#define AFTER_OPEN()                                                      \
    do {                                                                  \
        if (*p <= ' ') {                                                  \
            const uint8_t *q = skip_ws(p);                                \
            size_t n = (size_t)(q - p);                                   \
            fp->ws = p;                                                   \
            fp->ws_len = n <= 32 ? (uint32_t)n : 0;                       \
            fp->ws_mask = low_bits(fp->ws_len);                           \
            p = q;                                                        \
        }                                                                 \
        else {                                                            \
            fp->ws = SPACES;                                              \
            fp->ws_len = G.inline_ws_len;                                 \
            fp->ws_mask = G.inline_ws_len;                                \
        }                                                                 \
    } while (0)

/* false (without its first letter), null, true, as little-endian words */
static const uint32_t LITERAL_TEXT[4] = {0x65736C61u, 0x6C6C756Eu, 0x65757274u, 0};

#define DIGIT_CASES                                                       \
    case '-': case '0': case '1': case '2': case '3': case '4':           \
    case '5': case '6': case '7': case '8': case '9'

#define SCALAR_CASES(HINT)                                                \
    case '"':                                                             \
        obj = parse_string(ps, &p, HINT);                                 \
        break;                                                            \
    DIGIT_CASES:                                                          \
        obj = parse_number(ps, &p, NULL);                                 \
        break

/* true, false and null in objects: one path for all three, as it is often hard to predict which of them it is. */
#define LITERAL_CASES                                                     \
    case 't': case 'f': case 'n': {                                       \
        uint32_t which = *p >> 3 & 3, five = which == 0;                  \
        if (UNLIKELY(load_u32(p + five) != LITERAL_TEXT[which])) goto bad_value; \
        p += 4 + five;                                                    \
        obj = G.literal[which];     /* immortal */                        \
        break;                                                            \
    }

/* In a list, see now and then whether only such values follow.  If so, literal_run() has read the next ones. */
#define TRY_LITERALS()                                                    \
    do {                                                                  \
        if (UNLIKELY(--literals == 0)) {                                  \
            if (fp->ws_len == 0 || (fp->ws_len == 1 && *fp->ws == ' ')) { \
                const uint8_t *q = literal_run(ps, p, vp, fp->ws_len);    \
                if (LIKELY(q != p)) {                                     \
                    vp = ps->top;                                         \
                    p = q;                                                \
                    literals = 1; literal_pause = 4;                      \
                    goto array_next;                                      \
                }                                                         \
            }                                                             \
            literals = literal_pause = literal_pause < 64 ? literal_pause * 2 : 64; \
        }                                                                 \
    } while (0)

/* The same in arrays, where many of them may follow each other.  Now the CPU should guess the length and go on, not
   wait for it. */
#define LITERAL_CASES_IN_ARRAY                                            \
    case 't': case 'n': {                                                 \
        TRY_LITERALS();                                                   \
        uint32_t which = *p >> 3 & 3;                                     \
        if (UNLIKELY(load_u32(p) != LITERAL_TEXT[which])) goto bad_value; \
        p += 4;                                                           \
        obj = G.literal[which];                                           \
        break;                                                            \
    }                                                                     \
    case 'f':                                                             \
        TRY_LITERALS();                                                   \
        if (UNLIKELY(load_u32(p + 1) != LITERAL_TEXT[0])) goto bad_value; \
        p += 5;                                                           \
        obj = G.literal[0];                                               \
        break

/* Parse the document at ps->start.  Returns a new reference, or NULL with ps->err or an exception set. */
static PyObject *parse(Parser *ps)
{
    const uint8_t *p = skip_ws(ps->start);
    PyObject **vp = G.values;       /* next free value slot */
    Frame *fp = FRAMES;             /* innermost open container */
    Node *node = NULL;              /* objects: the key whose value is next */
    Node *nx;                       /* the key expected next */
    Hint *hint = &G.root_hint;
    PyObject *obj;
    uint32_t ints = 0, wait = 3, first_wait = 3, pause = 4;     /* so many integers in a list before the next try with int_run() */
    uint32_t literals = 2, literal_pause = 4;                   /* and so many of true, false and null for literal_run() */

    switch (*p) {
    case '{': goto open_object;
    case '[': goto open_array;
    SCALAR_CASES(NULL);
    LITERAL_CASES
    default: goto bad_value;
    }
    if (obj == NULL) {
        goto failed;
    }
    goto finish;

    /* ---- objects ---- */
open_object:
    p++;
    if (UNLIKELY(fp == FRAMES + MAX_DEPTH)) {
        goto too_deep;
    }
    if (UNLIKELY(*p == '}')) {
        goto empty_object;
    }
    fp++;
    fp->kind = OBJECT;
    fp->base = (size_t)(vp - G.values);
    fp->hint = hint;
    AFTER_OPEN();
    nx = hint->first;
    if (LIKELY(differ(p, nx->text, nx->mask) == 0 && nx->len <= 32)) {
        p += nx->len;
        fp->first = node = nx;
        goto object_value;
    }
    if (UNLIKELY(*p == '}')) {
        fp--;
        goto empty_object;
    }
    node = &ROOT_NODE;
    goto key_miss;

object_next:
    nx = node->next;
    if (LIKELY(*p == ',')) {
        p++;
        AFTER_COMMA();
object_key:
        if (LIKELY(differ(p, nx->text, nx->mask) == 0 && nx->len <= 32)) {
            p += nx->len;
            node = nx;
            goto object_value;
        }
        goto key_miss;
    }
    p = skip_ws(p);
    if (LIKELY(*p == '}')) {
        p++;
        goto close_object;
    }
    if (*p == ',') {
        p = skip_ws(p + 1);
        goto object_key;
    }
    fail(ps, p, "Expecting ',' delimiter");
    goto failed;

key_miss: {
    const uint8_t *value = p;
    if (node == &GENERIC) {     /* a shortcut through other_key() for remembered keys */
        nx = aside_get(aside_tag(&GENERIC, p));
        if (LIKELY(differ(p, nx->text, nx->mask) == 0 && nx->len - 1 < 32 && ps->nkeys < G.keys_cap && ps->glue_len != 0)) {
            KeyRef *k = &G.keys[ps->nkeys++];
            k->key = nx->key;
            k->raw = p + 1;
            k->hash = nx->hash;
            k->len = nx->name_len;
            k->kind = k->owned = 0;
            fp->key_hint = &nx->child;
            fp->strangers = 0;
            p += nx->len;
            goto object_value;
        }
    }
    node = node == &DICTIONARY ? one_time_key(ps, &value) : other_key(ps, fp, node, nx, &value);
    if (UNLIKELY(node == NULL)) {
        goto failed;
    }
    p = value;
}

object_value:
    switch (*p) {
    SCALAR_CASES(LIKELY(node != &GENERIC) ? &node->child : fp->key_hint);
    LITERAL_CASES
    case '{':
        fp->node = node;
        hint = LIKELY(node != &GENERIC) ? &node->child : fp->key_hint;
        goto open_object;
    case '[':
        fp->node = node;
        hint = LIKELY(node != &GENERIC) ? &node->child : fp->key_hint;
        goto open_array;
    case ' ': case '\n': case '\t': case '\r':
        p = skip_ws(p);
        goto object_value;
    default:
        goto bad_value;
    }
    if (UNLIKELY(obj == NULL)) {
        goto failed;
    }
    PUSH(obj);
    goto object_next;

close_object: {
    PyObject **src = G.values + fp->base;
    size_t n = (size_t)(vp - src);
    if (LIKELY(node != &GENERIC && node != &DICTIONARY)) {
        PyDictKeysObject *dk = node->dk;
        if (UNLIKELY(dk == NULL) && (dk = make_layout(node)) == NULL) {
            goto failed;
        }
        obj = LIKELY(n <= SHARED_KEYS_MAX_SIZE) ? dict_from_layout(dk, src, n) : dict_from_template(dk, src, n);
        fp->hint->first = fp->first;
    }
    else {
        obj = close_unlearned(ps, fp, src, n, node == &DICTIONARY);
    }
    if (UNLIKELY(obj == NULL)) {
        goto failed;
    }
    vp = src;
    fp--;
    goto close;
}

empty_object:
    p++;
    obj = new_dict(G.empty_keys, NULL, 0);
    if (UNLIKELY(obj == NULL)) {
        goto failed;
    }
    goto close;

    /* ---- arrays ---- */
open_array:
    p++;
    if (UNLIKELY(fp == FRAMES + MAX_DEPTH)) {
        goto too_deep;
    }
    if (*p == ']') {
        goto empty_array;
    }
    fp++;
    fp->kind = ARRAY;
    fp->base = (size_t)(vp - G.values);
    fp->hint = hint;
    ints = 0;
    wait = first_wait;
    AFTER_OPEN();
    if (UNLIKELY(*p == ']')) {
        fp--;
        goto empty_array;
    }

array_value:
    switch (*p) {
    case '"':
        obj = parse_string(ps, &p, fp->hint);
        break;
    DIGIT_CASES:
        if (UNLIKELY(ints >= wait)) {       /* now and then, see whether this is a list of integers */
            ints = 0;
            if (short_integer(p) && (fp->ws_len == 0 || (fp->ws_len == 1 && *fp->ws == ' '))) {
                const uint8_t *q = int_run(ps, p, vp, fp->ws_len);
                if (LIKELY(q != p)) {
                    vp = ps->top;
                    if (UNLIKELY(q == NULL)) {
                        goto failed;
                    }
                    p = q;
                    first_wait = 0;         /* the next list probably is one too */
                    wait = pause = 4;
                    goto array_next;
                }
            }
            wait = pause = pause < 64 ? pause * 2 : 64;
            first_wait = 3;
        }
        obj = parse_number(ps, &p, &ints);
        break;
    LITERAL_CASES_IN_ARRAY;
    case '{':
        hint = fp->hint;
        goto open_object;
    case '[':
        hint = fp->hint;
        goto open_array;
    case ' ': case '\n': case '\t': case '\r':
        p = skip_ws(p);
        goto array_value;
    default:
        goto bad_value;
    }
    if (UNLIKELY(obj == NULL)) {
        goto failed;
    }
    PUSH(obj);

array_next:
    if (LIKELY(*p == ',')) {
        p++;
        AFTER_COMMA();
        goto array_value;
    }
    p = skip_ws(p);
    if (LIKELY(*p == ']')) {
        p++;
        PyObject **src = G.values + fp->base;
        obj = new_list(src, (size_t)(vp - src));
        if (UNLIKELY(obj == NULL)) {
            goto failed;
        }
        vp = src;
        fp--;
        goto close;
    }
    if (*p == ',') {
        p = skip_ws(p + 1);
        goto array_value;
    }
    fail(ps, p, "Expecting ',' delimiter");
    goto failed;

empty_array:
    p++;
    obj = new_list(NULL, 0);
    if (UNLIKELY(obj == NULL)) {
        goto failed;
    }

    /* A container is complete; fp is the one around it. */
close:
    if (LIKELY(fp->kind == OBJECT)) {
        PUSH(obj);
        node = fp->node;
        goto object_next;
    }
    if (fp->kind == ARRAY) {
        PUSH(obj);
        goto array_next;
    }

finish:
    p = skip_ws(p);
    if (LIKELY(p == ps->end)) {
        return obj;
    }
    Py_DECREF(obj);
    return fail(ps, p, "Extra data");

too_deep:
    fail(ps, p - 1, "Too many levels of nesting at");
    goto failed;
bad_value:
    fail(ps, p, node == &END_NODE ? "Expecting property name enclosed in double quotes" : "Expecting value");   /* see set_up() */
failed:
    while (vp > G.values) {
        Py_DECREF(*--vp);
    }
    release_keys(G.keys, ps->nkeys);
    return NULL;
}

/* ---------------------------------------------------------------- garbage collector bookkeeping */

/* CPython starts a young collection when allocations exceed deallocations by a threshold.  It checks
   whenever a container is allocated; we do so on the first allocation opportunity, which is when the
   next document starts.  A freshly parsed tree cannot contain cycles, so there is nothing to gain from
   checking on the way out. */
INLINE void gc_check(PyThreadState *tstate)
{
    struct gc_generation *young = &G.gc->generations[0];
    if (UNLIKELY(young->count > young->threshold) && G.gc->enabled && young->threshold && !G.gc->collecting) {
        _Py_atomic_or_uintptr(&tstate->eval_breaker, _PY_GC_SCHEDULED_BIT);
    }
}

INLINE void gc_account(void)
{
    G.gc->generations[0].count += G.fresh;
    G.gc->heap_size += G.tracked;
    G.fresh = 0;
    G.tracked = 0;
}

/* ---------------------------------------------------------------- Python interface */

static void raise_error(Parser *ps, PyObject *source)
{
    size_t at = (size_t)(ps->err_at - ps->start), size = (size_t)(ps->end - ps->start);
    PyObject *doc = PyUnicode_Check(source) ? Py_NewRef(source)
                                            : PyUnicode_DecodeUTF8((const char *)ps->start, (Py_ssize_t)size, "replace");
    if (doc == NULL) {
        return;
    }
    Py_ssize_t pos = (Py_ssize_t)at;
    if (ps->chars == NULL) {    /* json.JSONDecodeError counts characters, not bytes */
        PyObject *before = PyUnicode_DecodeUTF8((const char *)ps->start, pos, "replace");
        if (before == NULL) {
            Py_DECREF(doc);
            return;
        }
        pos = PyUnicode_GET_LENGTH(before);
        Py_DECREF(before);
    }
    PyObject *exc = PyObject_CallFunction(G.decode_error, "sOn", ps->err, doc, pos);
    Py_DECREF(doc);
    if (exc != NULL) {
        PyErr_SetObject(G.decode_error, exc);
        Py_DECREF(exc);
    }
}

#ifdef JETJSON_GUARD
/* Test builds: put a copy of n bytes in front of an inaccessible page, with exactly `after` readable bytes behind it.
   What is in them, and in as many before it, must not matter, so it looks like the inside of a string. */
#include <windows.h>
static const uint8_t *guarded_copy(const void *s, size_t n, size_t after, int which)
{
    static uint8_t *bases[2];
    static size_t rooms[2];
    size_t need = (n + 2 * after + 2 * 4096 + 4095) & ~(size_t)4095;
    if (need > rooms[which]) {
        if (bases[which] != NULL) {
            VirtualFree(bases[which], 0, MEM_RELEASE);
        }
        rooms[which] = need * 2;
        bases[which] = VirtualAlloc(NULL, need * 2, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        DWORD old;
        VirtualProtect(bases[which], 4096, PAGE_NOACCESS, &old);
        VirtualProtect(bases[which] + need * 2 - 4096, 4096, PAGE_NOACCESS, &old);
    }
    uint8_t *p = bases[which] + rooms[which] - 4096 - after - n;
    memset(p - after, n & 1 ? 0xE3 : 0xF4, after);
    memcpy(p, s, n);
    memset(p + n, 0x81, after);
    p[n] = 0;
    return p;
}
#endif

static const uint8_t *padded_copy(const void *s, size_t n)
{
    if (n + 2 * PAD > G.pad_cap && grow_bytes(&G.pad, &G.pad_cap, n + 2 * PAD) < 0) {
        return NULL;
    }
    if (n > 512) {
        copy_large(G.pad + PAD, s, n);
    }
    else if (n != 0) {
        memcpy(G.pad + PAD, s, n);
    }
    memset(G.pad + PAD + n, 0, PAD);
    return G.pad + PAD;
}

static void forget_strings(void)
{
    for (size_t i = 1; i < (1 << SMALLSTR_BITS); i++) {     /* number 0 is the empty string */
        SMALL[i].text = 0;
        Py_CLEAR(SMALL[i].str);
    }
    for (size_t i = 0; i < (1 << KNOWN_BITS); i++) {
        KNOWN_TEXT[i][0] = 0;
        Py_CLEAR(KNOWN_STR[i]);
    }
}

static void forget_all(void)
{
    G.flush_pending = 0;
    flush_layouts();
    for (size_t i = 0; i < (1 << KEYS_BITS); i++) {
        forget_key(&KEYS[i][0]);
        forget_key(&KEYS[i][1]);
    }
    drop_dead();
    forget_strings();
}

/* After a document of n bytes, give back what is not worth keeping: big buffers, and strings that lie scattered
   among the results.  Every string that stays keeps a whole arena of memory from going back to the system. */
NOINLINE void trim(size_t n)
{
    if (n > HUGE_BYTES) {
        forget_all();
    }
    else if (n > KEEP_BYTES) {
        forget_strings();
    }
    if (G.pad_cap > KEEP_IMAGE) {
        PyMem_RawFree(G.pad);
        G.pad = NULL;
        G.pad_cap = 0;
    }
    if (G.scratch_cap > KEEP_BYTES) {
        PyMem_RawFree(G.scratch);
        G.scratch = NULL;
        G.scratch_cap = 0;
    }
    if (G.units_cap > KEEP_BYTES) {
        PyMem_RawFree(G.units);
        G.units = NULL;
        G.units_cap = 0;
    }
    if ((size_t)(G.values_end - G.values) * sizeof(PyObject *) > KEEP_BYTES) {
        size_t cap = KEEP_BYTES / sizeof(PyObject *);
        PyObject **p = PyMem_RawRealloc(G.values, (cap + 4) * sizeof(PyObject *));
        if (p != NULL) {
            G.values = p;
            G.values_end = p + cap;
        }
    }
    if (G.keys_cap * sizeof(KeyRef) > KEEP_BYTES) {
        size_t cap = KEEP_BYTES / sizeof(KeyRef);
        KeyRef *p = PyMem_RawRealloc(G.keys, cap * sizeof(KeyRef));
        if (p != NULL) {
            G.keys = p;
            G.keys_cap = cap;
        }
    }
    if (G.dead_cap * sizeof(PyObject *) > KEEP_BYTES && G.dead_count == 0) {
        PyMem_RawFree(G.dead);
        G.dead = NULL;
        G.dead_cap = 0;
    }
}

/* The buffer of an object that is neither bytes nor str. */
NOINLINE int get_buffer(PyObject *arg, Py_buffer *view)
{
    if (!PyObject_CheckBuffer(arg)) {
        PyErr_Format(PyExc_TypeError, "the JSON document must be str, bytes, bytearray or memoryview, not %.200s",
                     Py_TYPE(arg)->tp_name);
        return -1;
    }
    return PyObject_GetBuffer(arg, view, PyBUF_SIMPLE);
}

/* When the C stack runs low, CPython puts off releasing containers until the next time that one is released.  Do it
   now: during the parse it might run Python code, or free the container that G.anchor points to.
   If there is still too little stack left, nothing happens.  Then it must not happen in the parse either, so this has
   to be inline: no release in there may be made from higher up on the stack than this one. */
INLINE int empty_trashcan(void)
{
    PyObject *list = PyList_New(0);
    Py_XDECREF(list);
    return list != NULL ? 0 : -1;
}

/* The end of a call with a buffer or very long integers.  This may run any Python code. */
NOINLINE PyObject *settle(Parser *ps, Py_buffer *view, PyObject *res)
{
    if (view->obj != NULL) {
        PyObject *exc = PyErr_GetRaisedException();
        PyBuffer_Release(view);
        PyErr_SetRaisedException(exc);
    }
    return convert_later_ints(ps, res);
}

static PyObject *loads(PyObject *module, PyObject *arg)
{
    Py_buffer view;
    Parser ps = {0};
    PyThreadState *tstate = PyThreadState_Get();

    if (UNLIKELY(tstate->interp != G.interp)) {     /* others have pools and freelists of their own */
        PyErr_SetString(PyExc_RuntimeError, "jetjson can only be used in the main interpreter");
        return NULL;
    }
    view.obj = NULL;
    if (UNLIKELY(!PyBytes_Check(arg) && !PyUnicode_Check(arg)) && get_buffer(arg, &view) < 0) {
        return NULL;
    }
    if (UNLIKELY(tstate->delete_later != NULL) && empty_trashcan() < 0) {
        return settle(&ps, &view, NULL);
    }

    /* From here to the end of the parse, no Python code runs, no garbage collection and no other thread. */
    const uint8_t *s;
    size_t n;
    int copy = 0;
    if (LIKELY(PyBytes_Check(arg))) {
        s = (const uint8_t *)PyBytes_AS_STRING(arg);
        n = (size_t)PyBytes_GET_SIZE(arg);
    }
    else if (PyUnicode_Check(arg)) {
        s = PyUnicode_DATA(arg);
        n = (size_t)PyUnicode_GET_LENGTH(arg);
        if (UNLIKELY(!PyUnicode_IS_ASCII(arg))) {
            ps.chars = s;
            ps.kind = PyUnicode_KIND(arg);
        }
        /* Up to 7 bytes before the text are read too: see short_str(), which starts after a quote.  Usually they are
           the end of the object's header, but the text of a str subclass can be at the start of a page. */
        copy = ((uintptr_t)s & 4095) < 8;
    }
    else {
        s = view.buf;
        n = (size_t)view.len;
        copy = 1;               /* its text can change at any time, and there is no NUL after it */
    }
    /* The text is followed by a NUL.  Reading PAD bytes beyond it is harmless as long as they are on the
       same page; in the rare case that they are not, parse a copy. */
    copy |= ((uintptr_t)(s + n) & 4095) > 4096 - PAD;
    if (UNLIKELY(ps.chars != NULL)) {
        s = image_of(&ps, n);
    }
    else if (UNLIKELY(copy)) {
        s = padded_copy(s, n);
    }
    if (UNLIKELY(s == NULL)) {
        return settle(&ps, &view, NULL);
    }

#ifdef JETJSON_GUARD
    s = guarded_copy(s, n, PAD, 0);
    if (ps.chars != NULL) {
        ps.chars = guarded_copy(ps.chars, n * (size_t)ps.kind, (size_t)ps.kind, 1);
    }
#endif
    if (UNLIKELY(G.flush_pending)) {
        flush_layouts();
    }
    gc_check(tstate);
    /* tracemalloc and the debug hooks replace the allocator at run time.  The former also wants to know about objects
       that are recycled, so do without the freelists then. */
    struct _pymem_allocators *al = &_PyRuntime.allocators;
    G.used = LIKELY(al->standard.obj.malloc == G.pymalloc_malloc && al->standard.mem.malloc == G.pymalloc_malloc)
                 ? G.pymalloc_used : EMPTY_USED;
    G.fl = LIKELY(_PyRuntime.ref_tracer.tracer_func == NULL) ? &G.interp->object_state.freelists : &EMPTY_FREELISTS;

    G.anchor = (PyGC_Head *)G.gc->generation0->_gc_prev;

    ps.start = s;
    ps.end = s + n;
    PyObject *res = parse(&ps);
    gc_account();
    if (G.dead_count != 0) {
        drop_dead();
    }
    int again = 0;
    if (UNLIKELY(res == NULL) && !PyErr_Occurred()) {
        again = ps.holes;           /* that may be the reason, and a message needs the text anyway */
        if (!again) {
            raise_error(&ps, arg);  /* runs Python code once it is done with the text */
        }
    }
    if (UNLIKELY(n > KEEP_BYTES / 16)) {
        trim(n);
    }
    if (UNLIKELY(view.obj != NULL || ps.big != NULL)) {
        res = settle(&ps, &view, res);
    }
    if (UNLIKELY(again)) {
        G.no_holes = 1;
        res = loads(module, arg);
        G.no_holes = 0;
    }
    return res;
}

static PyObject *clear_cache(PyObject *Py_UNUSED(module), PyObject *Py_UNUSED(ignored))
{
    if (PyInterpreterState_Get() == G.interp) {
        forget_all();
    }
    Py_RETURN_NONE;
}

static PyObject *stats(PyObject *Py_UNUSED(module), PyObject *Py_UNUSED(ignored))
{
    return Py_BuildValue("{s:n,s:n,s:I,s:i,s:i}", "nodes", (Py_ssize_t)G.node_count, "unions", (Py_ssize_t)G.union_count,
                         "patience", G.patience, "pymalloc", G.pymalloc_used != EMPTY_USED, "sip13", G.sip13_ok);
}

PyDoc_STRVAR(loads_doc,
"loads(data, /)\n--\n\n"
"Parse a JSON document (str, bytes, bytearray or memoryview) into Python objects.");

static PyMethodDef METHODS[] = {
    {"loads", loads, METH_O, loads_doc},
    {"_clear_cache", clear_cache, METH_NOARGS, "Forget learned object layouts and cached strings."},
    {"_stats", stats, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL},
};

/* The interpreter that the state belongs to comes to its end: give everything back.  If the program starts another,
   importing the module there starts afresh. */
static void give_back(PyObject *Py_UNUSED(capsule))
{
    forget_all();
    Py_CLEAR(SMALL[0].str);
    Py_CLEAR(G.decode_error);
    PyMem_RawFree(G.values);
    PyMem_RawFree(G.keys);
    PyMem_RawFree(G.dead);
    PyMem_RawFree(G.pad);
    PyMem_RawFree(G.scratch);
    PyMem_RawFree(G.units);
    memset(&G, 0, sizeof(G));
}

/* Whether an object that is freed now becomes the head of the given freelist. */
static int recycles(PyObject *op, struct _Py_freelist *list)
{
    void *was = op;
    Py_XDECREF(op);
    return was != NULL && list->freelist == was;
}

/* This module relies on details of CPython that may change between releases, even minor ones.  Make sure that
   the running interpreter is laid out like the one we were compiled for. */
static int same_internals(PyInterpreterState *interp)
{
    const _Py_DebugOffsets *o = &_PyRuntime.debug_offsets;      /* the first field: always in place */
    if (memcmp(o->cookie, "xdebugpy", 8) != 0 || (Py_Version >> 16) != (PY_VERSION_HEX >> 16) || o->free_threaded) {
        return 0;
    }
#if PY_VERSION_HEX < 0x030F0000
    if (Py_Version < 0x030E05F0) {
        return 0;               /* 3.14.0 to 3.14.4 had a different garbage collector */
    }
#endif
    /* An interpreter with the JIT compiler has more fields at the very end of its state, which the headers do not
       tell.  That is fine, so compare what we use and not the total sizes. */
    if (o->interpreter_state.size < sizeof(PyInterpreterState) ||
        o->interpreter_state.size - sizeof(PyInterpreterState) != o->runtime_state.size - sizeof(_PyRuntimeState) ||
        o->interpreter_state.id != offsetof(PyInterpreterState, id) ||
        o->interpreter_state.gc != offsetof(PyInterpreterState, gc) ||
        o->interpreter_state.imports_modules != offsetof(PyInterpreterState, imports.modules) ||
        o->interpreter_state.sysdict != offsetof(PyInterpreterState, sysdict) ||
        o->interpreter_state.builtins != offsetof(PyInterpreterState, builtins) ||
        o->interpreter_state.code_object_generation != offsetof(PyInterpreterState, _code_object_generation) ||
        o->gc.size != sizeof(struct _gc_runtime_state) ||
        o->thread_state.size != sizeof(PyThreadState) ||
        o->debugger_support.eval_breaker != offsetof(PyThreadState, eval_breaker) ||
        o->dict_object.size != sizeof(PyDictObject) ||
        o->dict_object.ma_keys != offsetof(PyDictObject, ma_keys) ||
        o->dict_object.ma_values != offsetof(PyDictObject, ma_values) ||
        o->list_object.size != sizeof(PyListObject) ||
        o->list_object.ob_item != offsetof(PyListObject, ob_item) ||
        o->float_object.ob_fval != offsetof(PyFloatObject, ob_fval) ||
        o->long_object.lv_tag != offsetof(PyLongObject, long_value.lv_tag) ||
        o->long_object.ob_digit != offsetof(PyLongObject, long_value.ob_digit) ||
        o->unicode_object.state != offsetof(PyASCIIObject, state) ||
        o->unicode_object.length != offsetof(PyASCIIObject, length) ||
        o->unicode_object.asciiobject_size != sizeof(PyASCIIObject)) {
        return 0;
    }
    if (interp->gc.generation0 != &interp->gc.generations[0].head) {
        return 0;
    }
    PyMemAllocatorEx al;
    PyMem_GetAllocator(PYMEM_DOMAIN_OBJ, &al);
    if (al.malloc != _PyRuntime.allocators.standard.obj.malloc) {
        return 0;
    }
    PyMem_GetAllocator(PYMEM_DOMAIN_MEM, &al);
    if (al.malloc != _PyRuntime.allocators.standard.mem.malloc) {
        return 0;
    }
    for (long i = -_PY_NSMALLNEGINTS; i < _PY_NSMALLPOSINTS; i++) {
        PyObject *x = PyLong_FromLong(i);
        if (x == NULL || x != small_int((int)i)) {
            Py_XDECREF(x);
            return 0;
        }
    }
    struct _Py_freelists *fl = &interp->object_state.freelists;
    if (!recycles(PyFloat_FromDouble(0.123), &fl->floats) || !recycles(PyLong_FromLong(1234567), &fl->ints) ||
        !recycles(PyList_New(0), &fl->lists) || !recycles(PyDict_New(), &fl->dicts)) {
        return 0;
    }
    /* objects made here and there have the same bits */
    PyObject *a = PyUnicode_New(3, 127), *e = PyUnicode_New(3, 255), *u = PyUnicode_New(3, 0xFFFF);
    int ok = a != NULL && e != NULL && u != NULL &&
             (load_u32(&((PyASCIIObject *)a)->state) & 0xFF) == STATE_ASCII &&
             (load_u32(&((PyASCIIObject *)e)->state) & 0xFF) == STATE_KIND(1) &&
             (load_u32(&((PyASCIIObject *)u)->state) & 0xFF) == STATE_KIND(2) &&
             PyUnicode_DATA(a) == (void *)((char *)a + 40) && PyUnicode_DATA(u) == (void *)((char *)u + 56);
    Py_XDECREF(a);
    Py_XDECREF(e);
    Py_XDECREF(u);
    return ok;
}

/* Whether PyObject_Malloc() takes its blocks from the pools that we think it does. */
static int uses_pools(PyInterpreterState *interp)
{
    const char *name = _PyMem_GetCurrentAllocatorName();
    if (name == NULL || strcmp(name, "pymalloc") != 0 || interp->obmalloc == NULL) {
        return 0;
    }
    int ok = 1;
    for (uint32_t cls = 0; cls < 32; cls++) {
        void *p = PyObject_Malloc(((size_t)cls + 1) << 4);
        poolp pool = p != NULL ? (poolp)((uintptr_t)p & ~(uintptr_t)POOL_SIZE_MASK) : NULL;
        poolp head = interp->obmalloc->pools.used[cls + cls];
        /* a pool that still has free blocks after serving us is the first of its class */
        ok &= p != NULL && (head == head->nextpool || (head == pool ? pool->szidx == cls && pool->ref.count > 0 : 1));
        PyObject_Free(p);
        head = interp->obmalloc->pools.used[cls + cls];
        ok &= p == NULL || head == head->nextpool || head != pool || pool->freeblock == (pymem_block *)p;
    }
    return ok;
}

static int set_up(PyInterpreterState *interp)
{
    if (!same_internals(interp)) {
        if (!PyErr_Occurred()) {    /* it can also have run out of memory */
            PyErr_Format(PyExc_ImportError, Py_Version < 0x030E05F0 ? "jetjson needs CPython 3.14.5 or later, and this is %s" :
                         "this build of jetjson is for CPython " PY_VERSION " and does not fit this interpreter (%s); build it "
                         "from source for this version", Py_GetVersion());
        }
        return -1;
    }
    G.interp = interp;
    G.fl = &interp->object_state.freelists;
    G.gc = &interp->gc;
    G.literal[0] = Py_False;
    G.literal[1] = Py_None;
    G.literal[2] = Py_True;

    /* A size-class table on which every class looks exhausted, for when pymalloc is not in charge. */
    EMPTY_POOL.nextpool = EMPTY_POOL.prevpool = &EMPTY_POOL;
    for (size_t i = 0; i < Py_ARRAY_LENGTH(EMPTY_USED); i++) {
        EMPTY_USED[i] = &EMPTY_POOL;
    }
    int pools = uses_pools(interp);
    G.pymalloc_used = pools ? interp->obmalloc->pools.used : EMPTY_USED;
    G.pymalloc_malloc = pools ? _PyRuntime.allocators.standard.obj.malloc : NULL;

    PyObject *empty = PyDict_New();
    if (empty == NULL) {
        return -1;
    }
    G.empty_keys = ((PyDictObject *)empty)->ma_keys;    /* a static, immortal table */
    Py_DECREF(empty);

    size_t cap = 4096;
    G.values = PyMem_RawMalloc((cap + 4) * sizeof(PyObject *));
    G.keys_cap = 256;
    G.keys = PyMem_RawMalloc(G.keys_cap * sizeof(KeyRef));
    if (G.values == NULL || G.keys == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    G.values_end = G.values + cap;

    /* The end node's text is not valid UTF-8, and no image contains it either.  In an invalid document it might
       match, but as its length is 0 the parser then fails on the first of these bytes, taking it for a value. */
    memset(END_NODE.text, 0xC0, 32);
    END_NODE.mask = 0xFFFFFFFFu;
    END_NODE.full = END_NODE.text;
    END_NODE.next = END_NODE.child.first = &END_NODE;
    GENERIC.next = GENERIC.child.first = &END_NODE;
    DICTIONARY.next = DICTIONARY.child.first = &END_NODE;
    ROOT_NODE.next = ROOT_NODE.child.first = &END_NODE;
    for (size_t i = 0; i < (1 << KEYS_BITS); i++) {
        forget_key(&KEYS[i][0]);
        forget_key(&KEYS[i][1]);
    }
    FRAMES[0].kind = ROOT;
    init_tables();
    G.secret[0] = _Py_HashSecret.siphash.k0 ^ 0xA0761D6478BD642Full;   /* the secret is 0 if PYTHONHASHSEED is */
    G.secret[1] = _Py_HashSecret.siphash.k1 ^ 0xE7037ED1A0B428DBull;
    G.sip13_ok = 1;
    static const uint8_t sample[SIP_MAXLEN + 8] = "The quick brown fox jumps over the lazy dog; 0123456789 {}[]:,_-+";
    for (Py_ssize_t n = 1; n <= SIP_MAXLEN; n++) {
        G.sip13_ok &= sip13(sample, (size_t)n) == Py_HashBuffer(sample, n);
    }
    flush_layouts();
    SMALL[0].text = 0;
    SMALL[0].str = PyUnicode_FromStringAndSize(NULL, 0);
    G.decode_error = PyImport_ImportModuleAttrString("json", "JSONDecodeError");
    if (SMALL[0].str == NULL || G.decode_error == NULL) {
        return -1;
    }

    /* The state lives as long as the interpreter, not the module: functions can outlive that. */
    char name[64];      /* the address makes it unique, should there be another copy of this module */
    PyOS_snprintf(name, sizeof(name), "jetjson._core at %p", (void *)&G);
    PyObject *dict = PyInterpreterState_GetDict(interp);
    PyObject *capsule = dict != NULL ? PyCapsule_New(&G, NULL, give_back) : NULL;
    if (capsule == NULL || PyDict_SetItemString(dict, name, capsule) < 0) {
        Py_XDECREF(capsule);
        if (!PyErr_Occurred()) {
            PyErr_NoMemory();
        }
        return -1;
    }
    Py_DECREF(capsule);
    G.ready = 1;
    return 0;
}

static int module_exec(PyObject *Py_UNUSED(module))
{
    PyInterpreterState *interp = PyInterpreterState_Get();
    if (interp != PyInterpreterState_Main()) {
        PyErr_SetString(PyExc_ImportError, "jetjson can only be used in the main interpreter");
        return -1;
    }
    if (!G.ready && set_up(interp) < 0) {
        PyObject *exc = PyErr_GetRaisedException();
        give_back(NULL);
        PyErr_SetRaisedException(exc);
        return -1;
    }
    return 0;
}

/* The code is compiled for AVX2 and the bit manipulation instructions that came with it (Intel Haswell, AMD
   Excavator and later). */
static int cpu_supported(void)
{
#if defined(_MSC_VER) && !defined(__clang__)
    int a[4], b[4], c[4];
    __cpuidex(a, 1, 0);
    __cpuidex(b, 7, 0);
    __cpuidex(c, (int)0x80000001, 0);
    uint32_t ecx1 = (uint32_t)a[2], ebx7 = (uint32_t)b[1], ecx81 = (uint32_t)c[2];
    uint64_t xcr0 = ecx1 >> 27 & 1 ? _xgetbv(0) : 0;
#else
    uint32_t a, b, c, d, ecx1 = 0, ebx7 = 0, ecx81 = 0, lo = 0, hi = 0;
    if (__get_cpuid(1, &a, &b, &c, &d)) ecx1 = c;
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) ebx7 = b;
    if (__get_cpuid(0x80000001u, &a, &b, &c, &d)) ecx81 = c;
    if (ecx1 >> 27 & 1) __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    uint64_t xcr0 = lo;
#endif
    fast_movsb = ebx7 >> 9 & 1;
    const uint32_t need1 = 1u << 23 | 1u << 27 | 1u << 28;      /* POPCNT, OSXSAVE, AVX */
    const uint32_t need7 = 1u << 3 | 1u << 5 | 1u << 8;         /* BMI1, AVX2, BMI2 */
    return (ecx1 & need1) == need1 && (ebx7 & need7) == need7 && (ecx81 >> 5 & 1) && (xcr0 & 6) == 6;
}

static PyModuleDef_Slot SLOTS[] = {
    {Py_mod_exec, module_exec},
    {Py_mod_multiple_interpreters, Py_MOD_MULTIPLE_INTERPRETERS_NOT_SUPPORTED},
    {Py_mod_gil, Py_MOD_GIL_USED},
    {0, NULL},
};

static struct PyModuleDef MODULE = {
    PyModuleDef_HEAD_INIT, "jetjson._core", "A fast JSON parser.", 0, METHODS, SLOTS, NULL, NULL, NULL,
};

PyMODINIT_FUNC PyInit__core(void)
{
    if (!cpu_supported()) {
        PyErr_SetString(PyExc_ImportError, "jetjson needs a CPU with AVX2 and BMI2");
        return NULL;
    }
    return PyModuleDef_Init(&MODULE);
}
