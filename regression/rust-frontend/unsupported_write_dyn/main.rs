use std::fmt::Write;

fn main() {
    let mut s = String::new();
    let out: &mut dyn Write = &mut s;
    write!(out, "{}", 10u8).unwrap();
    assert!(s.len() == 1);
}
