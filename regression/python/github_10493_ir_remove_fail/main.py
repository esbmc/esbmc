def main() -> None:
    arr = nondet_list(nondet_int)
    if len(arr) != 3:
        return
    if arr[1] < 0:
        arr.remove(arr[1])
        assert len(arr) == 3


main()
