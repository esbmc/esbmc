use std::cell::{Cell, RefCell};

fn main() {
    let cell = RefCell::new(4u8);
    assert!(format!("{cell:?}") == "RefCell { value: 4 }");
    {
        let _shared = cell.borrow();
        assert!(format!("{cell:?}") == "RefCell { value: 4 }");
    }
    {
        let mut unique = cell.borrow_mut();
        *unique = 5;
        assert!(format!("{cell:?}") == "RefCell { value: <borrowed> }");
        assert!(format!("{unique:?}") == "5");
    }
    assert!(format!("{cell:?}") == "RefCell { value: 5 }");
    assert!(cell.try_borrow_mut().is_ok());
    assert!(format!("{:?}", Cell::new(true)) == "Cell { value: true }");
}
