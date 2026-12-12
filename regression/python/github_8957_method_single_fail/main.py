class M:
    def __init__(self, n):
        self.n = n

    def f(self):
        return self.n

    def get(self):
        return self.f


a = M(1)
g = a.get()
assert g() == 2
