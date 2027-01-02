def best(x: int, y: int):
    found = (0, 0)
    for pair in [(x, 1), (y, 2)]:
        found = max(found, pair)
    return found


def longest(a: str, b: str) -> str:
    return max(a, b) + "!"


calls = 0


def pair(i: int):
    global calls
    calls += 1
    return (i, 0)


assert best(3, 5) == (5, 2)
assert best(7, 5)[1] == 1
assert longest("ab", "b") == "b!"
assert min("ab", "b", "aa") == "aa"
assert max("", "a") == "a"
assert max((1, "b"), (1, "a"))[1] == "b"
assert max([(1, 2), (3, 4)]) == (3, 4)
assert min(pair(1), pair(2)) == (1, 0)
assert calls == 2
