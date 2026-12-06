BUFSIZE = 4
BUFSIZE_RANGE = range(BUFSIZE)


class Packet:

    def __init__(self):
        self.data = [0] * BUFSIZE


class Task:

    def fill(self, pkt):
        for i in BUFSIZE_RANGE:
            pkt.data[i] = i + 1
        return pkt.data[3]


def total(xs):
    s = 0
    for i in BUFSIZE_RANGE:
        s += xs[i]
    return s


p = Packet()
assert Task().fill(p) == 4
assert total(p.data) == 10
