# A method called on a fresh instance, C().ident(v), with a name that holds
# an int or a str by path: the call no longer types the parameter as int.
from esbmc import nondet_bool


class C:

    def ident(self, x):
        return x


if nondet_bool():
    v = 1
else:
    v = "a"
assert C().ident(v) == 1
