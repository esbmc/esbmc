class A:
    def __init__(self) -> None:
        self.xs = [1]


a = A()
raised = False
try:
    a.xs.push(2)
except AttributeError:
    raised = True
assert raised
