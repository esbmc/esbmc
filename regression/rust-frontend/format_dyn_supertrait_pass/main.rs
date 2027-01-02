use std::fmt::{self, Display};

trait Shape: Display {
    fn sides(&self) -> u8;
}
struct Square;
struct Triangle;
impl Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("square")
    }
}
impl Display for Triangle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("triangle")
    }
}
impl Shape for Square {
    fn sides(&self) -> u8 {
        4
    }
}
impl Shape for Triangle {
    fn sides(&self) -> u8 {
        3
    }
}
fn main() {
    let shape: Box<dyn Shape> = if esbmc::any_bool() {
        Box::new(Square)
    } else {
        Box::new(Triangle)
    };
    let text = shape.to_string();
    assert!((shape.sides() == 4) == (text == "square") && text.len() >= 6);
}
