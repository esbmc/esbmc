use std::fmt;

enum List {
    Nil,
    Cons(u8, Box<List>),
}
impl fmt::Display for List {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            List::Nil => f.write_char_twice('.'),
            List::Cons(n, rest) => {
                write!(f, "{n},")?;
                List::fmt(rest, f)
            }
        }
    }
}
trait Twice {
    fn write_char_twice(&mut self, c: char) -> fmt::Result;
}
impl<W: fmt::Write> Twice for W {
    fn write_char_twice(&mut self, c: char) -> fmt::Result {
        self.write_char(c)?;
        self.write_char(c)
    }
}
fn main() {
    let list = List::Cons(1, Box::new(List::Cons(2, Box::new(List::Nil))));
    assert!(list.to_string() == "1,2,..");
}
