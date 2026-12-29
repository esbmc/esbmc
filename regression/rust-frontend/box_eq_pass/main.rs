fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let (a, b) = (Box::new(x), Box::new(y));
    assert!((a == b) == (x == y));
    assert!((a != b) == (x != y));
    assert!(Some(a) != None);
}
