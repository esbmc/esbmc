// A box of a zero-sized value allocates nothing.
#[derive(PartialEq)]
struct Empty;

fn main() {
    let unit = Some(()).map(Box::new).unwrap();
    assert!(*unit == ());
    let empty = Some(Empty).map(Box::new).unwrap();
    assert!(*empty == Empty);
    std::mem::forget(empty);
}
