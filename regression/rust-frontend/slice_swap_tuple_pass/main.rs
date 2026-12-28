fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u32());
    let mut v = [(x, y), (2, 3), (4, 5)];
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let old = v;
    v.swap(0, i);
    assert!(v[i] == (x, y) && v[0] == old[i]);
    assert!(i == 1 || v[1] == (2, 3));
}
