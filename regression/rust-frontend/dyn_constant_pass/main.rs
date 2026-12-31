// Trait objects in a `const`, an associated `const`, an `Option` and behind
// another reference.
trait Shape {
    fn area(&self) -> u16;
    fn half(&self) -> u16 {
        self.area() / 2
    }
}

struct Square(u8);
struct Rect(u8, u16);
struct Point;

impl Shape for Square {
    fn area(&self) -> u16 {
        self.0 as u16 * self.0 as u16
    }
}
impl Shape for Rect {
    fn area(&self) -> u16 {
        self.0 as u16 * self.1
    }
}
impl Shape for Point {
    fn area(&self) -> u16 {
        0
    }
}

const SQUARE: &dyn Shape = &Square(5);
const NESTED: &&dyn Shape = &(&Point as &dyn Shape);
const SOME: Option<&dyn Shape> = Some(&Rect(2, 300));
const NONE: Option<&dyn Shape> = None;

trait Unit {
    const SHAPE: &'static dyn Shape;
}
impl Unit for u8 {
    const SHAPE: &'static dyn Shape = &Rect(1, 7);
}
impl Unit for u16 {
    const SHAPE: &'static dyn Shape = &Square(3);
}

fn unit_area<U: Unit>() -> u16 {
    U::SHAPE.area()
}

fn main() {
    let side = esbmc::any_u8();
    let local = Square(side);
    let shape = if side < 10 { SQUARE } else { &local };
    let expected = if side < 10 { 25 } else { side as u16 * side as u16 };
    assert!(shape.area() == expected);
    assert!(SQUARE.half() == 12);
    assert!(NESTED.area() == 0);
    assert!(SOME.is_some_and(|s| s.area() == 600));
    assert!(NONE.is_none());
    assert!(unit_area::<u8>() == 7);
    assert!(unit_area::<u16>() == 9);
}
