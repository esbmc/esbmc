def same(d: dict[str, int] | None) -> bool:
    if d is None:
        return False
    return d == {"a": 1}


assert not same({"a": 1})
