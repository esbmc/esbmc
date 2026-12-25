fn main() {
    let end = esbmc::any_usize();
    esbmc::assume(end < 3);
    let mut v = vec![10u8, 11, 12];
    v.drain(..end);
    assert!(v[0] != 12);
}
