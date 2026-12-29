use std::cell::Cell;

fn main() {
    let x = esbmc::any_u8();
    let a = Cell::new(x);
    let b = Cell::new(7);
    a.swap(&b);
    assert!(a.get() == 7 && b.get() == x);
}
