fn main() {
    let a = [1u8, 2, 3, 4];
    let s: &[u8] = &a;
    let end = esbmc::any_usize();
    esbmc::assume(end <= 5);
    let t = unsafe { s.get_unchecked(1..end) };
    assert!(t.len() <= 4);
}
