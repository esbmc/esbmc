def refused(value: int) -> bool:
    try:
        value.to_bytes(1, "big")
    except OverflowError:
        return True
    return False


def refused_signed(value: int) -> bool:
    try:
        value.to_bytes(1, "big", signed=True)
    except OverflowError:
        return True
    return False


assert refused(256) and refused(-1) and not refused(255) and not refused(0)
assert refused_signed(128) and refused_signed(-129)
assert not refused_signed(127) and not refused_signed(-128)
least = -1
assert least.to_bytes(1, "big", signed=True)[0] == 255
