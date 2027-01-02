import random


def func():
    return "Hello"


def func2():
    return 42


if random.random() < 0.5:
    code = "func()"
else:
    code = "func2()"
a = eval(code)
if code == "func()":
    assert a == "Hello"
else:
    assert a == 42
