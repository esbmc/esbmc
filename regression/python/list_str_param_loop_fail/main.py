def count(s: str) -> int:
    n = 0
    for _ in list(s):
        n += 1
    return n


assert count('abc') == 2
