fn main() {
    let a = [1u8, 2, 3, 4, 5, 6];
    let n = esbmc::any_usize();
    esbmc::assume(n <= 6 && n % 2 == 0);
    let s = &a[..n];
    let c = unsafe { s.as_chunks_unchecked::<2>() };
    assert!(c.len() * 2 == n);
    if n > 0 {
        assert!(c[0][0] == 1 && c[0][1] == 2);
        assert!(c[c.len() - 1][1] == n as u8);
    }
}
