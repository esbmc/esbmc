from typing import Optional


def empty(d: Optional[dict]) -> bool:
    return not d


assert not empty({})
