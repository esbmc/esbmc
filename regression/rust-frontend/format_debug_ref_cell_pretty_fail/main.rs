use std::cell::RefCell;

fn main() {
    let cell = RefCell::new(4u8);
    let _unique = cell.borrow_mut();
    let s = format!("{cell:#?}");
    assert!(s == "RefCell {\n<borrowed>,\n}");
}
