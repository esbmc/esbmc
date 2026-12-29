# The first def's recursion does not stand for the second's (#12895).
def total(n: int) -> int:
    return 0 if n == 0 else n + total(n - 1)


assert total(3) == 6


def total(n: int) -> int:
    return 0 if n == 0 else 10 * n + total(n - 1)


assert total(3) == 6
