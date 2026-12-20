# The index of a list of classes is an integer, positive or negative, so the
# list lowers to a runtime class selected by it.
class A:
    pass


def pick(i: int) -> None:
    assert type(2.5) is [int, float, str][i]


assert type(2.5) is [int, float][1]
assert type(A()) is [int, A][-1]
pick(1)
pick(-2)
