import _sv_verifier


def f(s: str) -> int:
    return len(s)


s = _sv_verifier.nondet_str()
assert f(s) == len(s) + 1
