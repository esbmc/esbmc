import random


class H:

    def __init__(self, flag):
        self.s: str | None = None
        if flag:
            self.s = "ab"


flag = random.random() < 0.5
h = H(flag)
if h.s is not None:
    assert h.s.upper() == "AB"
else:
    try:
        h.s.upper()
        assert False
    except AttributeError:
        pass
