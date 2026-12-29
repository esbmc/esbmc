use std::fmt::Write;

fn main() {
    let mut s = String::with_capacity(8);
    let start = s.as_ptr();
    write!(s, "{:.1}{:<3.1}|", "ab", 'é').unwrap();
    write!(s, "{:.0}{:.2}", "c", true).unwrap();
    assert!(s.as_str() == "aé  |tr");
    // Eight bytes, so the text did not move.
    assert!(s.len() == 8 && s.capacity() == 8 && s.as_ptr() == start);
}
