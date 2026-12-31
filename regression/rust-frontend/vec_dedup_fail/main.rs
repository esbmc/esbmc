fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let mut v = vec![x, x, y];
    v.dedup();
    if v.len() == 2 {
        assert!(v[1] == x);
    }
}
