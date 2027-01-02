use std::cell::RefCell;

fn main() {
    let cell = RefCell::new(1u8);
    let guard = cell.borrow_mut();
    let text = cell.try_borrow().unwrap_err().to_string();
    assert!(text == "RefCell already mutably borrowed");
    let text = cell.try_borrow_mut().unwrap_err().to_string();
    assert!(text == "RefCell already borrowed");
    drop(guard);
    let text = char::try_from(0xD800u32).unwrap_err().to_string();
    assert!(text == "converted integer out of range for `char`");
    let text = std::fmt::Error.to_string();
    assert!(text == "an error occurred when formatting an argument");
    let text = String::from_utf16(&[0xD800]).unwrap_err().to_string();
    assert!(text == "invalid utf-16: lone surrogate found");
    let text = u8::try_from(256u16).unwrap_err().to_string();
    assert!(text == "out of range integral type conversion attempted");
    let text = "yes".parse::<bool>().unwrap_err().to_string();
    assert!(text == "provided string was not `true` or `false`");
}
