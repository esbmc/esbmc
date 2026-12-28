use std::cell::RefCell;

fn main() {
    let c = RefCell::new([1u8, 2, 3]);
    let c: &RefCell<[u8]> = &c;
    c.borrow_mut()[1] = 5;
    assert!(c.borrow()[1] == 5);
}
