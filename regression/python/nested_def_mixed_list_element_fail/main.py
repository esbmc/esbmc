# A def nested in the loop's function is passed an element of a list mixing
# floats and strs.
def first_str(tokens):
    def check(t):
        assert t == '-'

    def show(t):
        return t

    for token in tokens:
        if not isinstance(token, float):
            check(token)
            assert show(token) == '+'


first_str([3.0, '+'])
first_str(['+', 2.5])
