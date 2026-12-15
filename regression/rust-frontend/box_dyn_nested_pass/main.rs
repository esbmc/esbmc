// A `Box<dyn Trait>` inside an `Option` or a struct is freed by the
// enclosing value's drop glue, so no object leaks.
trait Shape {
    fn area(&self) -> u32;
}

struct Square(u32);

impl Shape for Square {
    fn area(&self) -> u32 {
        self.0 * self.0
    }
}

struct Scene {
    first: Box<dyn Shape>,
    second: Option<Box<dyn Shape>>,
}

fn main() {
    let side = esbmc::any_u8() as u32;
    let s: Option<Box<dyn Shape>> = Some(Box::new(Square(2)));
    assert!(s.as_ref().map_or(0, |b| b.area()) == 4);
    let scene = Scene {
        first: Box::new(Square(side)),
        second: if side > 9 { Some(Box::new(Square(1))) } else { None },
    };
    assert!(scene.first.area() == side * side);
    assert!(scene.second.is_some() == (side > 9));
}
