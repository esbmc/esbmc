#![allow(dead_code)]
use std::fmt;

struct Lines;
impl fmt::Debug for Lines {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a\n\nb")?;
        f.write_char_twice()
    }
}
trait Twice {
    fn write_char_twice(&mut self) -> fmt::Result;
}
impl Twice for fmt::Formatter<'_> {
    fn write_char_twice(&mut self) -> fmt::Result {
        use fmt::Write;
        self.write_char('\n')?;
        write!(self, "{}", 7)
    }
}
#[derive(Debug)]
struct Outer(Lines);
fn main() {
    let s = format!("{:#?}", Outer(Lines));
    assert!(s == "Outer(\n    a\n    \n    b\n    7,\n)");
}
