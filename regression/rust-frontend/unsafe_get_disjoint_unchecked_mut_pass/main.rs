fn main() {
    let mut a = [1u8, 2, 3, 4];
    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    esbmc::assume(i < 4 && j < 4 && i != j);
    let [x, y] = unsafe { a.get_disjoint_unchecked_mut([i, j]) };
    *x = 7;
    *y = 9;
    assert!(a[i] == 7 && a[j] == 9);
}
