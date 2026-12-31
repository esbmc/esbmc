fn main() {
    let a = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let k = esbmc::any_usize();
    esbmc::assume(k <= 3);
    let s = &a[k..];
    let (p, m, q) = unsafe { s.align_to::<u16>() };
    assert!(p.len() + 2 * m.len() + q.len() == s.len());
    assert!(p.len() <= 1 && q.len() <= 1);
    assert!(m.as_ptr() as usize % 2 == 0);
    if m.len() > 0 {
        let first = p.len() + k;
        assert!(m[0] == u16::from_le_bytes([a[first], a[first + 1]]));
    }
}
