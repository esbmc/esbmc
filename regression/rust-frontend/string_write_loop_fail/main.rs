use std::fmt::Write;

fn main() {
    let mut s = String::new();
    for i in 9..12u8 {
        write!(&mut s, "{i},").unwrap();
    }
    assert!(s.as_str() != "9,10,11,");
}
