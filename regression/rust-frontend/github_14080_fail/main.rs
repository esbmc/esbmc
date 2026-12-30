use std::cell::Cell;

fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let a = Cell::new(x);
    let b = Cell::new(y);
    a.swap(&b);
    assert!(a.get() == x, "the swap changed nothing");
}
