use std::fmt::Write;

fn main() {
    let (n, c) = (10u8, 'é');
    let mut s = String::new();
    write!(s, "{n:*^5}{n:#x}{n:X}{n:o}{n:b}").unwrap();
    write!(s, "{:+04}{c:<3}{:>3}", 7i8, "z").unwrap();
    assert!(s.as_str() == "*10**0xaA121010+007é    y");
}
