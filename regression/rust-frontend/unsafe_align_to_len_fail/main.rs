fn main() {
    let a = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let k = esbmc::any_usize();
    esbmc::assume(k <= 3);
    let s = &a[k..];
    let (p, m, q) = unsafe { s.align_to::<u16>() };
    assert!(p.len() + m.len() + q.len() == s.len());
}
