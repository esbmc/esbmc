def keeps(s: set) -> bool:
    s.discard(1)
    return 1 in s


kept = keeps({1, 2})
assert kept
