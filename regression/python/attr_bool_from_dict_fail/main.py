class Exporter:
    def __init__(self, **kwargs):
        self.binary = kwargs.pop("binary", True)


e = Exporter(binary=False)
assert e.binary == False
assert e.binary
