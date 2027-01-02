def f() -> int:

    class A:

        def __init__(self) -> None:
            self.x = 1

        def m(self) -> int:
            return self.x

    return A().m()


assert f() == 2
