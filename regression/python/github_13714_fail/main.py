# #13714: `with` calls __exit__ when the body returns or raises.
class Resource:

    def __init__(self) -> None:
        self.exited: bool = False

    def __enter__(self) -> "Resource":
        return self

    def __exit__(self, exc_type: int, exc: int, traceback: int) -> None:
        self.exited = True


def leave_early() -> Resource:
    with Resource() as r:
        return r


r1 = leave_early()
try:
    with Resource() as r2:
        raise ValueError
except ValueError:
    pass
assert not (r1.exited and r2.exited)
