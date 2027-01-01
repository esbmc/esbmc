def primes() -> list[int]:
    return [2, 3, 5]


def digits() -> set[int]:
    return {1, 2}


def names() -> list[str]:
    return ["ann", "bob"]


order = []


def note(value: int) -> int:
    order.append(value)
    return value


def noted_list() -> list[int]:
    order.append(0)
    return [7, 8]


assert 3 in primes()
assert 4 not in primes()
assert 3.0 in primes()
assert 2 in digits() and 3 not in digits()
assert "bob" in names()
assert "eve" not in names()
assert 5 in sorted(primes())
assert note(7) in noted_list()
assert order == [7, 0]
assert [n for n in [1, 2, 3] if n in primes()] == [2, 3]
