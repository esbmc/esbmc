fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n <= 6);
    let mut expected = n;
    for i in (0..n).rev() {
        assert!(i + 1 == expected);
        expected -= 1;
    }
    assert!(expected == 0);
}
