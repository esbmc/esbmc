// Two boxes are distinct objects: writing through one leaves the other.
fn main() {
    let a = Box::new(1u8);
    let mut b = Box::new(1u8);
    *b = 2;
    assert!(*a == *b);
}
