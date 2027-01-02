def more(i: int, n: int) -> bool:
    return i < n


def main() -> None:
    x: int = 0
    while nondet_bool():
        x = 0
    assert x == 0

    n: int = nondet_int()
    i: int = 0
    y: int = 0
    while more(i, n):
        y = 1
        i = i + 1
    assert y == 0


main()
