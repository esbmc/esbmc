class A:
    def m(self) -> int:
        return 1


def run() -> None:
    o = cls()
    assert o.m() == 1


run()
cls = A
