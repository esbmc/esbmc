class __python_dict__pair:
    def __init__(self, size: int):
        self.size = size


sizes = {"a": 1}
try:
    sizes.update(__python_dict__pair(3))
    assert False
except TypeError:
    pass
