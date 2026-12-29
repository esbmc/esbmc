class V:
    def __init__(self, x: int):
        self.x = x

    def __rmul__(self, k):
        return k == 3


assert 4 * V(2)
