def run(c: bool) -> int:
    if c:
        return h()
    return 0


assert run(False) == 0


def h() -> int:
    return 1


assert run(True) == 1
