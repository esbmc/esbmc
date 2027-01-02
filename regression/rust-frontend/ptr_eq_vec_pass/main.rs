// Each buffer is an allocation of its own.
fn main() {
    let x = esbmc::any_u8();
    let (mut a, mut b) = (Vec::new(), Vec::new());
    a.push(x);
    b.push(x);
    assert!(a.as_ptr() != b.as_ptr());
    assert!(a.as_ptr() == &raw const a[0]);
}
