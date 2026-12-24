# A walrus binding bytes of another length changes the element's storage (#12911).
def h() -> int:
    s = b"ab"
    ws = [s, (s := b"yzw")]
    return ws[0][0]


assert h() == 97
