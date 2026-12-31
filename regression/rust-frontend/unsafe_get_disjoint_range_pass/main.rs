fn main() {
    let mut a = [1u8, 2, 3, 4];
    let s = esbmc::any_usize();
    let m = esbmc::any_usize();
    let e = esbmc::any_usize();
    esbmc::assume(s <= m && m <= e && e <= 4);
    let [x, y] = unsafe { a.get_disjoint_unchecked_mut([s..m, m..e]) };
    assert!(x.len() == m - s && y.len() == e - m);
    if !x.is_empty() {
        x[0] = 7;
    }
    if !y.is_empty() {
        y[0] = 9;
    }
    if s < m {
        assert!(a[s] == 7);
    }
    if m < e {
        assert!(a[m] == 9);
    }
}
