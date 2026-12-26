from json import JSONDecodeError as JSONDecodeError
from typing import IO, Any

__version__: str

def loads(data: str | bytes | bytearray | memoryview, /) -> Any: ...
def load(fp: IO[str] | IO[bytes], /) -> Any: ...
