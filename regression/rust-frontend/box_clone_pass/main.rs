// The clone is a new allocation: writing through it leaves the original.
fn main() {
    let x = esbmc::any_u32();
    let a = Box::new(x);
    let mut b = a.clone();
    assert!(*b == x);
    *b = x.wrapping_add(1);
    assert!(*a == x && *b != x);
}
