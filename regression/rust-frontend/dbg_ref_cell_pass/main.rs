use std::cell::RefCell;

fn main() {
    let cell = dbg!(RefCell::new(1u8));
    let _unique = dbg!(&cell).borrow_mut();
    dbg!(&cell);
    assert!(cell.try_borrow().is_err());
}
