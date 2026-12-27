# #13416: a name bound to an instance held in an attribute is that instance.
class Q:

    def __init__(self) -> None:
        self.v = 1


class P:

    def __init__(self) -> None:
        self.q = Q()


p = P()
r = p.q
p.q.v = 5
assert r.v == 5
r.v = 7
assert p.q.v == 7
