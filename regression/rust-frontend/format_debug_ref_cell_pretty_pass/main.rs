use std::cell::RefCell;

fn main() {
    let cell = Some(RefCell::new(4u8));
    assert!(
        format!("{cell:#?}")
            == "Some(\n    RefCell {\n        value: 4,\n    },\n)"
    );
    let _unique = cell.as_ref().unwrap().borrow_mut();
    assert!(
        format!("{cell:#?}")
            == "Some(\n    RefCell {\n        value: <borrowed>,\n    },\n)"
    );
}
