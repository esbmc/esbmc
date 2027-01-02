class Exporter:
    def __init__(self, **kwargs):
        self.binary = kwargs.pop("binary", True)


class Reader:
    def __init__(self, options: dict[str, bool]):
        self.strict = options["strict"]


assert Exporter(binary=False).binary == False
assert not Reader({"strict": False}).strict
