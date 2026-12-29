fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let (a, b): (Box<[u8]>, Box<[u8]>) = (Box::new([x, 2]), Box::new([y, 2]));
    let c: Box<[u8]> = Box::new([x]);
    assert!((a == b) == (x == y));
    assert!((a < b) == (x < y));
    assert!(c != a && c < a);
}
