from typing import Optional


def filled(d: Optional[dict[str, int]]) -> int:
    if d:
        return 1
    return 0


assert filled({}) == 1
