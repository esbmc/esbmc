import _sv_verifier
from from_import import func2

choice = abs(_sv_verifier.nondet_int()) % 3
if choice == 0:
    a = func2()
    assert a == "Hello from func1"
elif choice == 1:
    v = _sv_verifier.nondet_str()
    a = func2(v)
    assert a == v
else:
    v = _sv_verifier.nondet_int()
    a = func2(v)
    assert a == v + 1
