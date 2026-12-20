fn main() {
    let mut a = [1u8, 2, 3, 4];
    let m = esbmc::any_usize();
    esbmc::assume(m < 3);
    let [x, y] = unsafe { a.get_disjoint_unchecked_mut([0..=m, m + 1..=3]) };
    assert!(x.len() == m + 1 && y.len() == 3 - m);
    x[0] = 7;
    y[0] = 9;
    assert!(a[0] == 7 && a[m + 1] == 9);
}
