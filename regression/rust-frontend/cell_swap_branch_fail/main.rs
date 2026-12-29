use std::cell::Cell;

fn main() {
    let (a, b) = (Cell::new(1u8), Cell::new(2u8));
    let other = if esbmc::any_bool() { &a } else { &b };
    a.swap(other);
    assert!(a.get() == 2, "always another cell");
}
