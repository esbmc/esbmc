use std::fmt::Write;

// The `String` grows with each piece: 8 bytes, 23 for the letters and 46 for `\t`.
fn main() {
    let mut out = String::from("k=");
    assert!(write!(out, "{:?}{:?}", "abcdefghijklmnopqrst\t", 'é').is_ok());
    assert!(out == "k=\"abcdefghijklmnopqrst\\t\"'é'");
    assert!(out.capacity() == 46);
}
