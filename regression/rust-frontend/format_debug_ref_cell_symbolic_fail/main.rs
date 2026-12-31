use std::cell::RefCell;

fn main() {
    let borrowed = esbmc::any_bool();
    let cell = RefCell::new(7u8);
    let unique = if borrowed {
        Some(cell.borrow_mut())
    } else {
        None
    };
    let s = format!("{cell:?}");
    assert!(s.as_bytes()[17] == b'7');
    drop(unique);
}
