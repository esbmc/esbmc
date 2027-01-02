fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let end = esbmc::any_usize();
    esbmc::assume(end <= 1);
    let mut v = vec![x, y];
    v.extend_from_within(..end);
    assert!(v.len() == 2 + end);
    assert!(end == 0 || v[2] == x);
}
