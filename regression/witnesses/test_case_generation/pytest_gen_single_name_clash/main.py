# A name the generated replay binds itself (deque) keeps its argN name.
deque = nondet_int()
total = nondet_int()
assert deque + total != 3
