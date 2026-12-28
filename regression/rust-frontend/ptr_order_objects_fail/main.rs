// Rust does not say which of two objects has the lower address.
fn main() {
    let (a, b) = (1u8, 2u8);
    let (p, q) = (&raw const a, &raw const b);
    assert!(p < q || q < p);
}
