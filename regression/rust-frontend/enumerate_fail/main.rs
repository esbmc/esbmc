fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n <= 4);
    let mut last = 0usize;
    for (i, _) in (10..10 + n).enumerate() {
        last = i;
    }
    assert!(last != 3, "the last index is n - 1");
}
