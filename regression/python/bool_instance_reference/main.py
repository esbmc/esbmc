from typing import Optional


class C:
    pass


def make(b: bool) -> Optional[C]:
    if b:
        return C()
    return None


items = [C()]
x = items[0]
assert bool(x)

y = make(True)
assert bool(y)
z = make(False)
assert not bool(z)
