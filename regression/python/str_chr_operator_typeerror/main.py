def repeat(text: str, times: str) -> int:
    try:
        text * times
    except TypeError:
        return 1
    return 0


word = "ab"
raised = 0
try:
    word * word[1]
except TypeError:
    raised += 1
try:
    word[1] + 1
except TypeError:
    raised += 1
try:
    1.5 + word[1]
except TypeError:
    raised += 1
assert raised == 3
assert repeat(word, "3") == 1
assert word[1] * 2 == "bb"
assert word[1] + "c" == "bc"
assert chr(ord(word[0]) + 1) == "b"
