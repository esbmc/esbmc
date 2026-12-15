trait Shape {
    fn sides(&self) -> u8;
}

struct Square;

impl Shape for Square {
    fn sides(&self) -> u8 {
        4
    }
}

fn main() {
    let b: Box<dyn Shape> = Box::new(Square);
    assert!(b.sides() == 4);
}
