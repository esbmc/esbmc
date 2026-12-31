// A box of a zero-sized value allocates nothing: both hold one address.
fn main() {
    let (a, b) = (Box::new(()), Box::new(()));
    let (p, q): (*const (), *const ()) = (&*a, &*b);
    assert!(p != q);
}
