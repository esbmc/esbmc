fn main() {
    let a = [1u8, 2, 3, 4];
    let m = esbmc::any_usize();
    esbmc::assume(m <= 4);
    let (l, r) = unsafe { a.split_at_unchecked(m) };
    assert!(l.len() == m && r.len() == 4 - m);
    if m > 0 {
        assert!(l[0] == 1 && l[m - 1] == m as u8);
    }
    if m < 4 {
        assert!(r[0] == m as u8 + 1 && r[3 - m] == 4);
    }
}
