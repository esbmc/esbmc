# sum and all read the elements of a range with run-time bounds (#11088).
def total(n: int, m: int) -> int:
    return sum(range(n, m + 1))


def every(n: int, m: int) -> bool:
    return all(range(n, m))


assert total(1, 5) == 15
assert every(1, 5)
