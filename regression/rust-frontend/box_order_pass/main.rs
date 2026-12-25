use std::cmp::Ordering;
fn main() {
    let (x, y) = (esbmc::any_i8(), esbmc::any_i8());
    let (a, b) = (Box::new(x), Box::new(y));
    assert!((a < b) == (x < y));
    assert!((a <= b) == (x <= y));
    assert!((a > b) == (x > y));
    assert!((a >= b) == (x >= y));
    assert!(a.cmp(&b) == x.cmp(&y));
    assert!(a.partial_cmp(&b) == Some(x.cmp(&y)));
    assert!((a.cmp(&b) == Ordering::Equal) == (a == b));
    assert!(*a.max(b) == x.max(y));
}
