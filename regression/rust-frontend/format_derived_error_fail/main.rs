#![allow(dead_code)]
use std::fmt;

struct Fails(bool);
impl fmt::Debug for Fails {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 {
            Err(fmt::Error)
        } else {
            Ok(())
        }
    }
}
#[derive(Debug)]
struct T(Fails, ());
fn main() {
    use fmt::Write;
    let mut s = String::new();
    assert!(write!(s, "{:?}", T(Fails(false), ())).is_ok());
    assert!(s == "T(, ())");
    // After an error the builder writes nothing more.
    assert!(write!(s, "{:?}", T(Fails(true), ())).is_err());
    assert!(s == "T(, ())T(, ())");
}
