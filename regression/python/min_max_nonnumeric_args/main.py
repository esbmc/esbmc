def main() -> None:
    # max()/min() over multiple list arguments is rejected with a clean
    # diagnostic instead of crashing the SMT backend in compute_pointer_offset.
    # Several strs or tuples are supported (min_max_of_tuples).
    assert max([1, 2], [1, 3]) == [1, 3]


main()
