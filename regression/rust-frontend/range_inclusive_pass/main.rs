fn main() {
    let start = esbmc::any_u8();
    esbmc::assume(start >= 250);
    let mut count: u32 = 0;
    let mut last = 0u8;
    for i in start..=u8::MAX {
        last = i;
        count += 1;
    }
    assert!(last == u8::MAX);
    assert!(count == 256 - start as u32);
}
