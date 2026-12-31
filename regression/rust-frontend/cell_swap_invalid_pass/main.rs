use std::cell::Cell;

fn main() {
    let (a, b) = (Cell::new(true), Cell::new(false));
    let x = esbmc::any_u8();
    esbmc::assume(x <= 1);
    unsafe { *(a.as_ptr() as *mut u8) = x };
    a.swap(&b);
    assert!(!a.get() && b.get() == (x == 1));
}
