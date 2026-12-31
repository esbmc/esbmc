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
    assert!((s.len() == 29) == borrowed);
    assert!((s.as_bytes()[17] == b'<') == borrowed);
    drop(unique);
}
