class A:
    def m(self) -> int:
        return h()


def h() -> int:
    return 2


assert A().m() == 2
