class A:
    pass


def pick(i: int) -> None:
    assert type(2.5) is [int, float, str][i]


assert type(A()) is [int, A][-1]
pick(2)
