use std::fmt::Write;

fn put<W: Write>(mut out: W) {
    write!(out, "{}", 10u8).unwrap();
}
fn main() {
    let mut s = String::new();
    put(&mut s);
    assert!(s.len() == 1);
}
