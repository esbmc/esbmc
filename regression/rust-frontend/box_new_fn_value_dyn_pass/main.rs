// `Box::new` behind `dyn Fn` and `Box<dyn FnOnce>`, and a box made by it as `dyn`.
trait Shape {
    fn area(&self) -> u16;
}

struct Square(u8);

impl Shape for Square {
    fn area(&self) -> u16 {
        self.0 as u16 * self.0 as u16
    }
}

fn main() {
    let x = esbmc::any_u8();
    let make: &dyn Fn(u8) -> Box<u8> = &Box::new;
    assert!(*make(x) == x);
    let once: Box<dyn FnOnce(u8) -> Box<u8>> = Box::new(Box::new);
    assert!(*once(x) == x);
    let shape: Box<dyn Shape> = Some(Square(3)).map(Box::new).unwrap();
    assert!(shape.area() == 9);
}
