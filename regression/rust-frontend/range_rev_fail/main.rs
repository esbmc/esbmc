fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n <= 6);
    // The first value is n - 1, so only n = 6 fails.
    for i in (0..n).rev() {
        assert!(i != 5);
        break;
    }
}
