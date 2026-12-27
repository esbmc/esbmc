use std::fmt::Write;

fn main() {
    let (n, h) = (5u32, 10u8);
    let mut s = String::with_capacity(5);
    let before = s.as_ptr();
    write!(s, "{n}{h:>4x}").unwrap();
    assert!(s.as_ptr() == before);
    assert!(s.capacity() - s.len() >= 5);
}
