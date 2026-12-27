use std::fmt::Write;

fn main() {
    let mut s = String::new();
    write!(s, "{}", 40u8).unwrap();
    assert!(s.len() == 2);
    std::mem::forget(s);
}
