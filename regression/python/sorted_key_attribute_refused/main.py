def run():
    w = {(1, 2): 10, (3, 4): 20}
    order = [(3, 4), (1, 2)]
    # Only __getitem__ and a dict's get are read as a subscript; any other bound
    # method would be emitted as a call that nothing gets the chance to rewrite,
    # so it must still be refused rather than sorted with the key ignored.
    for edge in sorted(w, key=order.index):
        u, v = edge
        assert u < v


run()
