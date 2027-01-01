use std::cell::RefCell;

fn main() {
    let cell = RefCell::new(4u8);
    let unique = cell.borrow_mut();
    assert!(format!("{cell:?}") == "RefCell { value: <borrowed> }");
    let s = format!("{cell:?}");
    assert!(s == "RefCell { value: 4 }");
    drop(unique);
}
