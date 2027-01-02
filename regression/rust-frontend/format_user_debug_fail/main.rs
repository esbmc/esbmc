use std::fmt;

struct Id(u8);
impl fmt::Display for Id {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.0)
    }
}
impl fmt::Debug for Id {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Id {self}")
    }
}
#[derive(Debug)]
enum Color {
    Red,
    Green,
}
fn show<T: fmt::Display, U: fmt::Debug>(t: T, u: U) -> String {
    format!("{t}/{u:?}")
}
fn main() {
    assert!(show(1u8, Id(2)) == "1/Id #2");
    assert!(show(&Id(3), Color::Green) == "Id #3/Green");
    assert!(show("r", &Color::Red) == "r/Red");
}
