// The end of `a` may be the start of `b`.
fn main() {
    let (a, b) = ([1u8; 4], [2u8; 4]);
    let n = esbmc::any_usize();
    esbmc::assume(n <= 4);
    assert!(a.as_ptr().wrapping_add(n) != b.as_ptr());
}
