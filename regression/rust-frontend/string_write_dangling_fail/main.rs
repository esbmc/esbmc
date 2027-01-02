use std::fmt::Write;

fn main() {
    let n = 5u32;
    let mut s = String::new();
    write!(s, "{n}").unwrap();
    let digit = s.as_ptr();
    s.push_str("abcdefgh");
    assert!(unsafe { *digit } == b'5');
}
