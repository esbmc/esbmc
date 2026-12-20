from typing import Optional


class C:
    pass


def make(b: bool) -> Optional[C]:
    if b:
        return C()
    return None


z = make(False)
assert bool(z)
