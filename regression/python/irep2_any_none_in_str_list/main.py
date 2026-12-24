from typing import Any


def has(x: Any, xs: list[str]) -> bool:
    return x in xs


assert not has(None, ["ab", "cd"])
