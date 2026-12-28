def chars(s: str) -> list:
    return list(s)


def second(s: str) -> str:
    return list(s)[1]


def count(s: str) -> int:
    n = 0
    for _ in list(s):
        n += 1
    return n


def grown(s: str) -> int:
    letters = list(s)
    letters.append('z')
    return len(letters)


assert chars('xy') == ['x', 'y']
assert chars('') == []
assert second('xy') == 'y'
assert count('abc') == 3
assert grown('xy') == 3
