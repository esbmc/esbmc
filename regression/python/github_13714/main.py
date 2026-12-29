# #13714: `with` calls __exit__ when the body returns or raises.
class Resource:

    def __init__(self) -> None:
        self.exited: bool = False

    def __enter__(self) -> "Resource":
        return self

    def __exit__(self, exc_type: int, exc: int, traceback: int) -> None:
        self.exited = True

    def read(self, fail: bool) -> int:
        if fail:
            raise ValueError
        return 1


def leave_early() -> Resource:
    with Resource() as r:
        return r


def read_or_default(fail: bool) -> int:
    try:
        with Resource() as r:
            return r.read(fail) + int(r.exited)
    except ValueError:
        return -1


r1 = leave_early()
assert r1.exited
assert read_or_default(False) == 1
assert read_or_default(True) == -1

caught = False
try:
    with Resource() as r2:
        raise ValueError
except ValueError:
    caught = True
assert caught
assert r2.exited
