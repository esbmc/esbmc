def f() -> int:

    class A:
        x: int = 1

        def m(self) -> int:
            return self.x

    return A().m()


assert f() == 2
