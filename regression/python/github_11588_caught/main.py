def run() -> int:
    return h()


try:
    run()
    assert False
except NameError:
    pass


def h() -> int:
    return 1


assert run() == 1
