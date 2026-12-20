def run() -> int:
    return h()


assert run() == 1


def h() -> int:
    return 1
