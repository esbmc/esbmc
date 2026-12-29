use std::cell::RefCell;

fn main() {
    let cell = dbg!(RefCell::new(1u8));
    assert!(*cell.borrow() == 1);
}
