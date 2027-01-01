use std::fmt::Write;

fn main() {
    let mut s = String::from("a");
    assert!(write!(s, "{:?}b", vec![1u8, 2]).is_ok());
    assert!(s == "a[1, 2]b");
}
