use std::fmt::Write;

fn main() {
    let mut out = String::from("ab");
    let width = out.len() + 1;
    write!(out, "{:>width$}", 'c').unwrap();
    assert!(out.as_bytes()[2] == b'c');
}
