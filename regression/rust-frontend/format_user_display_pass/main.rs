use std::fmt;

struct Point(i8, i8);
impl fmt::Display for Point {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.0, self.1)
    }
}
fn main() {
    let p = Point(-1, 20);
    assert!(format!("<{p}>") == "<(-1, 20)>");
}
