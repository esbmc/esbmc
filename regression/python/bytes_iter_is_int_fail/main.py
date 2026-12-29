# #8090: iterating over bytes gives ints, which never equal a str.
X = b"ab"


def first(s):
    for c in s:
        return c


assert first(X) == "a"
