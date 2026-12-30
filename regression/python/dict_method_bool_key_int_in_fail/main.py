class M:

    def mk(self):
        return {True: 7}


o = M()
d = o.mk()
assert 1 in d
assert 2 in d
