# bytearray from a str and an encoding is not modelled. Before #5515 an
# unmodelled bytearray crashed symex with an uncaught type2t::symbolic_type_excp
# (SIGABRT) on item assignment; it must produce a clean diagnostic instead.
b = bytearray("abc", "utf-8")
b[0] = 9
assert b[0] == 9
