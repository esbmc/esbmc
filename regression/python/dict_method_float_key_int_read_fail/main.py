class M:

    def mk(self):
        return {1.0: 5}


d = M().mk()
assert d[1] == 6
