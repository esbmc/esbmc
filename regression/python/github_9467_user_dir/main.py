def dir() -> list[int]:
    return [1, 2]


class A:

    def vars(self) -> int:
        return 3


assert dir() == [1, 2]
assert A().vars() == 3
