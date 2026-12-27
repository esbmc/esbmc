use std::fmt::Write;

fn main() {
    let mut s = String::from("a");
    write!(s, "b{}", 7u8).unwrap();
    write!(s, "").unwrap();
    writeln!(s, "{:>3}{}", -1i8, true).unwrap();
    writeln!(s).unwrap();
    let c = 'c';
    assert!(write!(s, "{c}{0:02x}{0}{1}", 10u16, "z").is_ok());
    assert!(s.as_str() == "ab7 -1true\n\nc0a10y");
}
