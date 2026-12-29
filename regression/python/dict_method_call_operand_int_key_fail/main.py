class M:

    def mk(self):
        return {1.0: 5}


assert 1 not in M().mk()
