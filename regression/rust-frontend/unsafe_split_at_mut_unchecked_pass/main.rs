fn main() {
    let mut a = [1u8, 2, 3, 4];
    let m = esbmc::any_usize();
    esbmc::assume(m <= 4);
    let (l, r) = unsafe { a.split_at_mut_unchecked(m) };
    assert!(l.len() == m && r.len() == 4 - m);
    if m > 0 {
        l[m - 1] = 9;
    }
    if m < 4 {
        r[0] = 8;
    }
    if m > 0 {
        assert!(a[m - 1] == 9);
    }
    if m < 4 {
        assert!(a[m] == 8);
    }
}
