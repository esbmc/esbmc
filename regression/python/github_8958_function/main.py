def f():
    for i in range(3):
        try:
            a += i
        except NameError:
            a = i
    return a

assert f() == 3
