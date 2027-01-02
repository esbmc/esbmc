fn main() {
    let mut a = [1u8, 2, 3, 4];
    let i = esbmc::any_usize();
    esbmc::assume(i < 6 && i != 0);
    let [x, y] = unsafe { a.get_disjoint_unchecked_mut([0, i]) };
    *x = 7;
    *y = 9;
}
