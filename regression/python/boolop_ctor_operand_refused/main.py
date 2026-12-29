from typing import Optional


class C:

    def __init__(self, n: int):
        assert n >= 0
        self.n = n


o: Optional[C] = None
t: Optional[C] = None
# The nested `and` plants its operands' statements unguarded, so C(-1) would
# run although Python never evaluates it: refused rather than built.
w = o or (t and C(-1))
assert w is None
