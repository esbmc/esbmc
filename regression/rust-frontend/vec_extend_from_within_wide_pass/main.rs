fn main() {
    let (x, y) = (esbmc::any_u32(), esbmc::any_u32());
    let mut v = vec![x, y];
    v.extend_from_within(..1);
    assert!(v.len() == 3 && v[0] == x && v[1] == y && v[2] == x);
}
