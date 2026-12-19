fn main() {
    let mut a = [1u8, 2, 3, 4, 5, 6];
    let n = esbmc::any_usize();
    esbmc::assume(n <= 6 && n % 2 == 0);
    let s = &mut a[..n];
    let c = unsafe { s.as_chunks_unchecked_mut::<2>() };
    assert!(c.len() * 2 == n);
    if n > 0 {
        c[0][1] = 9;
        assert!(a[1] == 9);
    }
}
