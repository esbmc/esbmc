fn main() {
    let mut v = vec![1u8, 2];
    let at = esbmc::any_usize();
    esbmc::assume(at >= 2);
    let tail = v.split_off(at);
    assert!(tail.is_empty());
}
