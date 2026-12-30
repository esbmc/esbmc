#![allow(dead_code)]
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Debug)]
struct Shared {
    id: u8,
    data: Rc<RefCell<Option<bool>>>,
}
fn main() {
    let data = Rc::new(RefCell::new(None));
    let shared = Shared {
        id: 1,
        data: data.clone(),
    };
    *data.borrow_mut() = Some(true);
    assert!(format!("{shared:?}") == "Shared { id: 1, data: RefCell { value: Some(true) } }");
    let _unique = data.borrow_mut();
    assert!(format!("{shared:?}") == "Shared { id: 1, data: RefCell { value: <borrowed> } }");
}
