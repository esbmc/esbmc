use std::fmt::Write;

fn main() {
    let mut s = String::new();
    write!(s, "{:.1}", "ab").unwrap();
    assert!(s.len() == 2);
}
