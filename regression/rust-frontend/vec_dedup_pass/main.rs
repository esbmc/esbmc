fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let mut v = vec![x, x, y];
    v.dedup();
    assert!(v[0] == x);
    if x == y {
        assert!(v.len() == 1);
    } else {
        assert!(v.len() == 2 && v[1] == y);
    }
}
