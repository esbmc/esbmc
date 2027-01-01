class P:

    def size(self) -> int:
        return 1

    def other(self):
        r = P()
        r = Q()
        return r


class Q:

    def size(self) -> int:
        return 2


ps = [P()]
ps[0] = ps[0].other()
assert ps[0].size() == 2
