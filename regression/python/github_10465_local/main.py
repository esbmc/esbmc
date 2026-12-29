# #10465: a local mixed literal, also looped over, is sorted with its int kept.
def f() -> None:
    l = [2.5, 1]
    t = 0.0
    for x in l:
        t += x
    s = sorted(l)
    assert t == 3.5
    assert s[0] == 1 and type(s[0]) is int and s[1] == 2.5


f()
