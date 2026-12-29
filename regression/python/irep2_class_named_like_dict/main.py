class __python_dict__pair:
    def __init__(self, size: int):
        self.size = size

    def __getitem__(self, step: int) -> int:
        return self.size + step


pair = __python_dict__pair(3)
assert pair[4] == 7
