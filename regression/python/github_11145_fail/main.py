BUFSIZE = 4
BUFSIZE_RANGE = range(BUFSIZE)


class Packet:

    def __init__(self):
        self.data = [0] * BUFSIZE


def fill(pkt):
    for i in BUFSIZE_RANGE:
        pkt.data[i] = i + 1


p = Packet()
fill(p)
assert p.data[3] == 3
