class A:
    def m(self) -> int:
        return h()


assert A().m() == 2


def h() -> int:
    return 2
