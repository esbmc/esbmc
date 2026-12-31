fn main() {
    let (x, y) = (esbmc::any_i8(), esbmc::any_i8());
    let (a, b) = (Box::new(Box::new(x)), Box::new(Box::new(y)));
    assert!((a < b) == (x < y));
    assert!((a == b) == (x == y));
    assert!(a.cmp(&b) == x.cmp(&y));
}
