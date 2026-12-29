fn main() {
    let mut a = [0u8; 8];
    let k = esbmc::any_usize();
    esbmc::assume(k <= 3);
    let s = &mut a[k..];
    let (p, m, q) = unsafe { s.align_to_mut::<u32>() };
    let (pl, ml, ql) = (p.len(), m.len(), q.len());
    assert!(pl + 4 * ml + ql == 8 - k);
    if ml > 0 {
        m[0] = 0x0403_0201;
        assert!(a[k + pl] == 1 && a[k + pl + 3] == 4);
    }
}
