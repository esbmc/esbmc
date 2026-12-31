fn main() {
    let x = esbmc::any_i64();
    let a = [[[0, 1], [2, 3]], [[4, 5], [x, 7]]];
    assert_ne!(a, [[[0, 1], [2, 3]], [[4, 5], [i64::MIN, 7]]]);
}
