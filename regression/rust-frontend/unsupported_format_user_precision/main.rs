use std::fmt;

struct Point(i8, i8);
impl fmt::Display for Point {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.0, self.1)
    }
}
fn main() {
    assert!(format!("{:.1}", Point(1, 2)).len() == 6);
}
