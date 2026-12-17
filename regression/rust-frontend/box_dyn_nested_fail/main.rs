// `mem::forget` on a struct skips its drop glue, so the `Box<dyn Trait>` it
// holds leaks; the `Option<Box<dyn Trait>>` is dropped and freed first.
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
}

fn main() {
    let side = esbmc::any_u8() as u32;
    {
        let freed: Option<Box<dyn Shape>> = Some(Box::new(Square(1)));
        assert!(freed.is_some());
    }
    let scene = Scene {
        first: Box::new(Square(side)),
    };
    assert!(scene.first.area() == side * side);
    std::mem::forget(scene);
}
