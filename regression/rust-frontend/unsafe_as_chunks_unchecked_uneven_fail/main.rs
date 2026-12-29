fn main() {
    let a = [1u8, 2, 3, 4, 5, 6];
    let n = esbmc::any_usize();
    esbmc::assume(n <= 6);
    let s = &a[..n];
    let c = unsafe { s.as_chunks_unchecked::<2>() };
    assert!(c.len() * 2 == n);
}
