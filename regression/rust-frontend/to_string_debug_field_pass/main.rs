#![allow(dead_code)]
use std::fmt;

#[derive(Debug)]
struct Inner(u8);
struct Outer(Inner);
impl fmt::Display for Outer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<{:?}>", self.0)
    }
}
fn main() {
    let s = Outer(Inner(9)).to_string();
    assert!(s == "<Inner(9)>");
}
