def g(xs):
    out = []
    out.extend(xs)
    assert out[0] == (1, 2)


g([(1, 2)])
