def lookup(d: dict[str, str], k: str) -> str:
    v = d.get(k)
    if v is None:
        return 'none'
    return v


assert lookup({'k': 'a'}, 'z') == 'a'
