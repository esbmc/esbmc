import _sv_verifier


def count(s: str, i: int) -> int:
    if i == len(s):
        return 0
    return 1 + count(s, i + 1)


s = _sv_verifier.nondet_str()
if len(s) <= 4:
    assert count(s, 0) == len(s)
