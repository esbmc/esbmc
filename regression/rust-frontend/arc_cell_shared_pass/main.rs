use std::cell::Cell;
use std::sync::Arc;

fn main() {
    let x = esbmc::any_u8();
    let a = Arc::new(Cell::new(0u8));
    let b = Arc::clone(&a);
    b.set(x);
    assert!(a.get() == x);
}
