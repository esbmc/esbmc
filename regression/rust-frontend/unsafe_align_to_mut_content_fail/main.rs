fn main() {
    let mut a = [0u8; 8];
    let k = esbmc::any_usize();
    esbmc::assume(k <= 3);
    let s = &mut a[k..];
    let (p, m, _) = unsafe { s.align_to_mut::<u32>() };
    let pl = p.len();
    if m.len() > 0 {
        m[0] = 0x0403_0201;
        assert!(a[k + pl] == 4);
    }
}
