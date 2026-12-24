import lib
from lib import C
from lib import C as D

C().m(3)
assert not D().m("ab")
