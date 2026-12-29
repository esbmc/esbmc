use std::fmt::Write;

fn main() {
    let mut s = String::new();
    write!(s, "{:.1}|", "ab").unwrap();
    assert!(s.as_str() == "ab|");
}
