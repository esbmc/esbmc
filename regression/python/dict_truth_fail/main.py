from typing import Optional


def filled(d: Optional[dict[str, int]]) -> None:
    if not d is None:
        assert d


filled({})
