fn main() {
    let start = esbmc::any_u8();
    esbmc::assume(start >= 250);
    let mut count: u32 = 0;
    for _ in start..=u8::MAX {
        count += 1;
    }
    assert!(count < 6);
}
