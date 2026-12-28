#![allow(dead_code)]
use std::fmt;

struct Fails;
impl fmt::Debug for Fails {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        Err(fmt::Error)
    }
}
#[derive(Debug)]
struct S {
    a: Fails,
    b: (),
}
fn main() {
    use fmt::Write;
    let mut s = String::new();
    assert!(write!(s, "{:?}", S { a: Fails, b: () }).is_err());
    assert!(s == "S { a: , b: () }");
}
