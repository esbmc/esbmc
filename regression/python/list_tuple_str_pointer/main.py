def tag(name: str) -> tuple[str, int]:
    return (name, 1)


def tagged(name: str):
    return [(name, 1)]


pairs = [(name, 1) for name in ["ab", "bc"]]
assert ("bc", 1) in pairs
assert ("b", 1) not in pairs
assert pairs == [("ab", 1), ("bc", 1)]
assert tag("bc") in pairs
assert pairs.index(("bc", 1)) == 1
assert tagged("a") == [("a", 1)]
