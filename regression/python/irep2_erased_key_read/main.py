def f(d):
    ks = list(d.keys())
    k = ks[0]
    assert k == "ab"

f({"ab": 1})
