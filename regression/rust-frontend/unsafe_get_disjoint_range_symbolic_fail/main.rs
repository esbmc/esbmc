fn main() {
    let mut a = [1u8, 2, 3, 4];
    let s = esbmc::any_usize();
    let m = esbmc::any_usize();
    let e = esbmc::any_usize();
    esbmc::assume(s <= m && m <= e && e <= 4);
    // `m - 1..e` starts one element before `m..e` does, so it overlaps `s..m`
    // whenever `s < m` and the second range is non-empty.
    esbmc::assume(m >= 1);
    let [_x, _y] = unsafe { a.get_disjoint_unchecked_mut([s..m, m - 1..e]) };
}
