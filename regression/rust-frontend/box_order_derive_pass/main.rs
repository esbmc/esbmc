#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Pair(Box<u8>, Option<Box<u8>>);
fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let (z, w) = (esbmc::any_u8(), esbmc::any_u8());
    let a = Pair(Box::new(x), Some(Box::new(z)));
    let b = Pair(Box::new(y), Some(Box::new(w)));
    assert!((a < b) == (x < y || (x == y && z < w)));
    assert!((a == b) == (x == y && z == w));
    assert!(Pair(Box::new(x), None) < a);
}
