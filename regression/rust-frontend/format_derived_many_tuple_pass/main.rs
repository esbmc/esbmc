#![allow(dead_code)]

#[derive(Debug)]
struct T(u8, bool, (), (), (), i8);
fn main() {
    let s = format!("{:?}", T(1, true, (), (), (), -6));
    assert!(s == "T(1, true, (), (), (), -6)");
}
