"""A fast JSON parser for CPython 3.14 and 3.15."""

from json import JSONDecodeError

from ._core import loads

__all__ = ["loads", "load", "JSONDecodeError"]
__version__ = "0.2.0"


def load(fp, /):
    """Parse the JSON document in a readable file object."""
    return loads(fp.read())
